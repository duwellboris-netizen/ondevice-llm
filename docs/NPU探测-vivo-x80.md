# vivo X80（MT6983）NPU 探测记录（2026-12-27）

目标：确认这台天玑 9000 能否通过可用的软件路径驱动 NPU（APU），以及能跑什么。

## 1. 设备侧现状

- `/vendor/lib64/`：`libneuron_adapter_mgvi.so`、`libneuron_runtime.5.so`、`libneuron_graph_delegate.mtk.so`、
  `libneuron_wrapper.so`、`libneuron_platform.so`（XRP/VPU 驱动）、`libapusys*.so` 等全套 APU 运行时。
- 这些库不在 `public.libraries.txt`，但文件对 App uid 可读（`run-as` 验证）。
- **关键入口：标准 NNAPI**。`service list` 有 4 个 MTK 设备 + CPU 参考：
  `mtk-dsp_shim` / `mtk-gpu_shim` / `mtk-mdla_shim` / **`mtk-neuron_shim`（NeuroPilot / APU）**，均 NNAPI 1.3（featureLevel 31）。
- `ANeuralNetworks_getDeviceCount` 返回 5 个设备（`scripts/npu_probe/probe.c` 验证）。

## 2. NNAPI 算子支持矩阵（`scripts/npu_probe/ops2.c`、`ops3.c`）

通过 `ANeuralNetworksModel_getSupportedOperationsForDevices` 实测（✓=支持）：

| 算子 | neuron(NPU) | gpu | mdla | dsp |
|---|---|---|---|---|
| FULLY_CONNECTED fp32 | ✓ | ✓ | – | – |
| FULLY_CONNECTED int8 | ✓ | – | ✓ | – |
| ADD / MUL / SOFTMAX | ✓ | ✓ | – | ✓ |
| SQRT / LOGISTIC / TANH / RELU6 | ✓ | ✓ | – | 部分 |
| TRANSPOSE / RESHAPE / CONCATENATION / QUANTIZE | ✓ | 部分 | – | 部分 |
| **REDUCE_SUM / MEAN（→ LayerNorm）** | ✗ | ✗ | ✗ | ✗ |
| **BATCH_MATMUL（→ 注意力 QKᵀ）** | ✗ | ✗ | ✗ | ✗ |
| FULLY_CONNECTED fp16 | ✓ | ✓ | ✓ | – |
| **CONV_2D int8**（filter 维度 `{oc,kh,kw,ic}`，7 输入：in/filter/bias/padding/stride/dilation/activation） | ✓ | – | ✓ | – |
| EMBEDDING_LOOKUP | ✗ | ✗ | ✗ | ✗ |

CONV_2D 实测执行：int8 [1,112,112,3]→[1,110,110,32]（10.5 MMAC）neuron 3.98 ms、mdla 4.25 ms、CPU 参考 3.60 ms。

注意：新版 NNAPI 校验规则——标量参数用 `ANEURALNETWORKS_INT32/FLOAT32/BOOL`（非 rank0 张量）；
ADD/MUL 需 3 个输入（含 activation）、FULLY_CONNECTED 需 4 个输入（含 activation）、
REDUCE_SUM/MEAN 需 3 个输入（含 keepDims）、BATCH_MATMUL 需 4 个输入。

## 3. NPU 执行基准：大 FC int8（`scripts/npu_probe/fcb.c`、`fcb2.c`）

- 单次大层（[1,4096]×[16384,4096] int8，67M MAC）：neuron 6.52 ms、mdla 5.26 ms、CPU 参考 5.80 ms。
- 大 batch（[16,4096]×[16384,4096] int8，1.07G MAC，类 prefill）：**neuron 12.59 ms（≈170 GOPS）**、
  mdla 14.82 ms、CPU 参考 25.90 ms。
- 小层（[1,2048]×[8192,2048]）：neuron 4.26 ms、CPU 参考 2.92 ms（小尺寸下调用开销占比大）。
- 结论：NPU 确实在执行（neuron/mdla 与 CPU 参考数值一致），大 batch 时有优势；单 token（batch=1）下
  与 llama.cpp CPU i8mm 内核（约 34 GMAC/s ≈ 68 GOPS）相比没有优势（NNAPI 路径调用开销/后端效率待优化）。

## 4. 对项目的含义

- NPU 可用入口 = NNAPI（`mtk-neuron_shim`）。**MT6983 的 NPU 只能做 FC/元素级算子**，
  LayerNorm（REDUCE/MEAN）和注意力（BATCH_MATMUL）不被支持 → 整个 Qwen2.5-VL 无法全量上 NPU。
- 可行形态：混合执行（NPU 跑 FC/FFN，CPU 跑注意力与 LayerNorm）；需要把模型转成 NNAPI/TFLite 图
  （静态 shape、KV cache 做外部张量）——工程量大；且实测当前 NNAPI int8 路径在 batch=1 不如现有 CPU 内核。
- **混合执行已验证**（`scripts/npu_probe/hybrid.c`）：一个模型里 FC（neuron）+ REDUCE_SUM（CPU 回退），
  `ANeuralNetworksCompilation_createForDevices({neuron, nnapi-reference})` 编译/执行成功且数值正确
  （out=32.0）——NNAPI 可按算子自动切分 NPU/CPU。
- 下一步建议：① 验证 NeuroPilot TFLite 委托（`libneuron_graph_delegate.mtk.so`）是否比 NNAPI 直调更快；
  ② 设计混合 PoC（小文本 LLM：FC/conv 上 NPU、注意力/LayerNorm 在 CPU），量化 NPU 参与率与端到端加速；
  ③ 评估 Qwen2.5-VL 转换工作量后再决定是否立项。

## 5. NeuroPilot TFLite 直连 API（`libtflite_mtk.so`，2026-12-27 续）

- 实际加载位置：`/system_ext/lib64/libtflite_mtk.so`（6.7MB，导出 72 个 `ANeuroPilotTFLite_*` 符号）；
  同目录还有 `libneuronusdk_adapter.mtk.so`(13.6MB)、`libneuron_graph_delegate.mtk.so`、`libneuronservice_adapter.mtk.so`。
  `/vendor/lib64/libtflite_mtk.so` 是 4.5MB 的另一版本。
- `dlopen("libtflite_mtk.so")` 在 shell 进程即可加载。已验证的调用约定（与 onnxsim PR #2071 一致，并经反汇编确认）：
  - `ANeuroPilotTFLiteOptions_create(&opts)`（出参在前）
  - `ANeuroPilotTFLite_create(&model, path, opts, NULL)`
  - `ANeuroPilotTFLite_setInputTensorData(model, input_index, data, bytes)`（bytes 必须等于张量字节数）
  - `ANeuroPilotTFLite_invoke(model)`
  - `ANeuroPilotTFLite_getOutputTensorData(model, output_index, out, bytes)`（bytes 必须精确等于输出字节数，
    否则报 `tensor size not match`——这是 PR 作者卡住的点，已解决）
  - `ANeuroPilotTFLite_getTensorCount(model, 0/1, &n)`、`ANeuroPilotTFLite_free(model)`
- 用 Python(flatbuffers+tflite) 手工构造的极小模型 `tiny_fc_relu.tflite`（FC fp32 [1,8]→[1,4]+ReLU）
  与 `tiny_conv_relu.tflite`（Conv2D fp32）跑通全链路：`create rc=0 → invoke rc=0 → getOutput rc=0`，
  输出 `[1.000, 2.000, 0.000, 3.000]` 正确。
- **但当前实际执行在 TFLite XNNPACK CPU delegate 上**（logcat：`BuildGraph ... useNNAPI: 0`、
  `Created TensorFlow Lite XNNPACK delegate for CPU`），尚未触发 Neuron delegate
  （库中存在 `Added Neuron Delegate`、`TfLiteNeuronDelegate`、`Neuron Delegate Kernel Init` 字符串）。
- 已尝试但未生效的开关：`setDisallowNnApiCpu(1)`、`setAcceleratorName("neuron"/"mtknpu"/...)`、
  `setAccelerationMode(0/1/2)`（mode=1 报 `Nnapi is not available`）、`setAcceleratorFlag(0..64)`、
  `setMinimumLogSeverity(0..5)`、`create/createAdv`（`createCustom/createAdvCustom` 传 NULL 会段错误，签名待解）。
- 下一步：继续找 Neuron delegate 的开启方式（如 `createCustom` 的正确参数、`setBlackWhiteListsOptions`、
  `setOperationCheckMode`，或直接沿 NNAPI 混合图路线：已证明 NNAPI 可把 FC/CONV 分给 `mtk-neuron_shim` 执行）。

