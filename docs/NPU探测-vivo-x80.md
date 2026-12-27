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
