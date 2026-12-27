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

## 6. 突破：NPU 执行真正跑通（2026-12-27）

在 Android 16（SDK 36）上，`libtflite_mtk.so` 的 NNAPI 路径被库内门禁关闭：
- `0x4b65b8` 读取 `ro.build.version.sdk`，**SDK >= 36 直接置 NNAPI 不可用**（初始化提前返回，NNAPI 函数表未填充）；
- 因此 `setAccelerationMode(1)` 报 `Nnapi is not available`，NNAPI delegate 路径会调到空函数指针崩溃。

绕过方法（仅在独立测试进程里，安全可控）：
1. **符号插桩**：测试程序导出 `__system_property_get`（`-Wl,--export-dynamic`），对 `ro.build.version.sdk` 返回 "34"，其余透传（`dlsym(RTLD_NEXT)`）。库重置初始化后 NNAPI 函数表完整填充，`useNNAPI: 1` 生效。
2. **直接写 options 字节**：`((unsigned char*)opts)[2] = 1`（`useNNAPI`），绕过同样被门禁拦住的 `setAccelerationMode(1)`。
3. `create(&model, path, opts, NULL)` → `setInputTensorData` → `invoke` → `getOutputTensorData`。

结果（logcat 证据）：
```
Found interface mtk-neuron_shim (version = 5.1.1)
BuildGraph, allowFp16PrecisionForFp32: 1 execParallel: 1 useNNAPI: 1
Created TensorFlow Lite delegate for NNAPI.
Added NNAPI Delegate
Replacing 1 out of 1 node(s) with delegate (TfLiteNnapiDelegate) node
ExecutionPlan::SimpleBody::finish: compilation finished successfully on mtk-neuron_shim
```
- tiny FC fp32 `[1,8]→[1,4]`：NPU 0.86 ms/次（XNNPACK 0.80 ms），输出 `[1,2,0,3]` 正确
- 大 fp32 FC `[1,2048]×[8192,2048]`（33.5 MFLOP，`big_fc_fp32.tflite` 67MB）：
  **NPU 2.69 ms/次 vs XNNPACK CPU 2.33 ms/次，输出哈希一致（`c953ba5e`）**
- int8 FC 模型（`big_fc_int8.tflite`）被 NNAPI 拒：`ANEURALNETWORKS_BAD_DATA while adding operation`（待查，LLM 需要 int8，重要）

注意事项：
- 以上 hack 仅存在于测试进程；进 App 需在 App 进程内做受控 interpose（默认透传，仅调库期间覆盖）。
- Android 16 上 NNAPI 被厂商库默认禁用；依赖此绕过属于未公开行为，需在目标机上充分回归。
- `createAdvCustom(out, path, customOps, options)` 的参数顺序为 customOps 在 options 之前。
- 脚本：`scripts/npu_probe/neuropilot_t.c`、`build_big_fc.py`、`build_big_fc_fp32.py`

## 7. 进一步验证（2026-12-27 续）

在打通 NPU 执行后继续测：
- **int8 模型**：TFLite int8 FC 必须用 **INT8 输入/输出**（`TensorType.INT8`, zero_point=0；UINT8 输入会被
  NNAPI delegate 拒：`ANEURALNETWORKS_BAD_DATA`）。修正后 int8 FC `[1,2048]×[8192,2048]`：
  NPU 1.57 ms vs XNNPACK 1.27 ms，输出哈希一致；batch=16：NPU 1.95 ms vs XNNPACK 1.18 ms。
- **多层链**（FC→ReLU→FC，3 op，int8，21M MAC）：`Replacing 3 out of 3 node(s) with delegate
  (TfLiteNnapiDelegate) node, yielding 1 partitions`，编译在 `mtk-neuron_shim`；
  NPU 1.50 ms vs XNNPACK 1.49 ms，输出哈希一致（`693e3309`）。
- 结论（现阶段）：NPU 路径可用且数值正确，小/中尺寸下单次 invoke 与 XNNPACK 相近
  （XNNPACK 是强 CPU 实现；NPU 价值在释放 CPU、功耗，以及大计算量的 prefill/推理场景待测）。
- 脚本：`scripts/npu_probe/build_chain2.py`、`build_big_fc_b16.py`、`build_big_fc.py`（int8）。

## 8. App 进程内验证（2026-12-27 续）

问题：MTK 私有 TFLite 路径能否在 App 里用？→ **不能**：
```
NPU probe: dlopen(name) failed: library "libtflite_mtk.so" not found
NPU probe: dlopen(abs) failed: ... is not accessible for the namespace "clns-9"
```
App（untrusted_app）的 linker namespace 只暴露 public.libraries；`libtflite_mtk.so`/`libneuronusdk_adapter.mtk.so`
都不可 dlopen（除非改系统/root，不做）。

**可行路线：App 直接用标准 NNAPI（公开 NDK API `libneuralnetworks.so`）**。在 `com.ondevice.vqa`
进程内实测（`setprop debug.vqa.nnapi_probe 1` 触发 `llama_bridge.cpp: nnapi_probe_once()`）：
```
NNAPI probe: getDeviceCount rc=0 n=5
NNAPI probe: dev[0..4]: mtk-dsp_shim(4) / mtk-gpu_shim(3) / mtk-mdla_shim(4) / mtk-neuron_shim(4) / nnapi-reference(2)
NNAPI probe: model finish rc=0
NNAPI probe: mtk-neuron_shim supported rc=0 ok=1
NNAPI probe: mtk-neuron_shim compute rc=0 4.32ms out=[8.0, 0.0, 0.0, 0.0] (expect 8,0,0,0)
NNAPI probe: mtk-gpu_shim compute rc=0 8.71ms out=[8.0, 0.0, 0.0, 0.0]
NNAPI probe: nnapi-reference compute rc=0 2.59ms out=[8.0, 0.0, 0.0, 0.0]
```
结论：**App 内可直接经 NNAPI 在 mtk-neuron_shim（NPU）上编译并执行模型，输出正确**；
这是后续集成的正式路径（替代 shell 阶段的 `libtflite_mtk.so` + 插桩 hack；那个仅作为原理验证保留）。
`nnapi_probe_once()` 用 `dlopen("libneuralnetworks.so") + dlsym` 实现（避免 minSdk 28 下 API 29 函数的编译期限制）。

## 9. 算子矩阵修正与完整结论（2026-12-27 续）

- **MEAN 支持**（此前误判）：MEAN 需 3 输入 `(input, axes(INT32张量), keepDims(INT32 标量))`；
  neuron/gpu 均 YES。TFLite 侧验证：`FC(int8)→MEAN(int8)` 2/2 节点整体委托、1 个 partition，
  编译在 `mtk-neuron_shim`，输出与 XNNPACK 一致（251）。
- **DIV、SUB 支持**（3 输入含 activation），neuron/gpu YES；REDUCE_SUM 在设备侧不支持（BOOL keepDims 可构图但 no；
  INT32 keepDims 校验失败）；MAXIMUM/MINIMUM 构图校验失败。
- 汇总：NPU 可用的 Transformer 组件 = **FC(int8/fp32/fp16) + MEAN/SUB/MUL/ADD/SQRT/DIV/SOFTMAX/
  LOGISTIC/TANH/QUANTIZE/TRANSPOSE/RESHAPE/CONCAT/CONV_2D** → **LayerNorm/RMSNorm 可完全由 NPU 支持算子组合**；
  唯一缺口 = attention 的 **BATCH_MATMUL**（不支持，但 decode 时计算量 <0.1%，可交给 CPU 回退）。
- 设备列表 `{mtk-neuron_shim, nnapi-reference}` 的混合同模编译/执行已早先验证（FC+REDUCE_SUM）。
- 脚本：`scripts/npu_probe/ops5.c`、`build_partial.py`（FC→MEAN 混合图）。

## 10. 量化算子矩阵（2026-12-27 续）

`ops6.c`：QUANT8_ASYMM（u8, zp=128）与 QUANT8_ASYMM_SIGNED（i8, zp=0）在 neuron 上：
- ✅ ADD / MUL / SUB / MEAN / SOFTMAX / LOGISTIC / TANH / RELU / RELU6（u8 与 i8 都 YES）；DIV 仅 i8 YES（u8 构图失败）
- ❌ 量化 SQRT 构图失败（NNAPI SQRT 仅浮点）
- `ops7.c`：**DEQUANTIZE u8/i8 → FLOAT32 在 neuron 上 YES**

→ int8 LayerNorm/RMSNorm 可在 NPU 上通过 `DEQUANTIZE → fp32(MEAN/SUB/MUL/ADD/SQRT/DIV) → QUANTIZE`
完整表达；加上 FC/INT8、elementwise、softmax，Transformer 除 attention 的 BATCH_MATMUL 外商用算子齐备。

## 11. 规模化性能对照（2026-12-27 续）

TFLite+NNAPI(NPU) vs XNNPACK(CPU)，int8 FC `2048→32768`（67M MAC，权重 67MB），输出哈希两者一致：

| 形状 | NPU | XNNPACK CPU |
|---|---|---|
| B=1（67M MAC） | 4.45 ms | 3.39 ms |
| B=16（1.07G MAC，prefill 类） | **2.65 ms**（100 次均值） | 3.02 ms（100 次均值） |

- 大 batch 下 NPU 已略快于 XNNPACK；单 token 仍 CPU 略快。
- NPU 编译（首次 create）约 3.2s/进程；之后 invoke 才计入上表。
- 脚本：`scripts/npu_probe/build_fc_bench.py`（参数：out 文件 IN OUT B）。

## 12. 单层 Transformer 组件 NNAPI 端到端 PoC（2026-12-27 续）

- **PoC-A**（`scripts/npu_probe/poc_a.c`，fp32，单设备 neuron）：
  RMSNorm(MEAN/SUB/MUL/ADD/SQRT/DIV) + SwiGLU FFN(3×FC + LOGISTIC + MUL) + 残差，共 16 op，
  `mtk-neuron_shim` 全支持；编译 400 ms；**2.04 ms/iter**；与 C 朴素参考实现 max abs diff **1.8e-7**。
- **PoC-B**（`scripts/npu_probe/poc_b.c`，fp32，混合设备 `{mtk-neuron_shim, nnapi-reference}`）：
  Q/K/V(FC) + RESHAPE + TRANSPOSE + CONCAT(KV cache 与当前 token) + BATCH_MATMUL(QK^T, adjY) +
  缩放 + SOFTMAX + BATCH_MATMUL(·V) + RESHAPE + Wo(FC)，共 12 op；
  编译 460 ms；**4.07 ms/iter**（纯 CPU 参考 0.09 ms，小图下混合调度开销为主）；
  与参考 max abs diff **2.0e-9**（纯 CPU 参考 2.8e-9）。
- 注意：RESHAPE 是平铺重解释，`[CTX,H]` 缓存展成 `[NH,CTX,HD]` 前必须 TRANSPOSE `{1,0,2}`。
- 结论：**单 token 解码步的全部组件均可在 NNAPI 图中表达并数值正确执行**（NPU 跑 FC/归一化/逐元素，
  仅 BATCH_MATMUL 走 CPU 参考设备）。

## 14. int8 量化层0实测（2026-12-27 续）

脚本：`scripts/npu_probe/qwen05_layer0/{poc_c_prep_q8.py,part1n_q8.c,part2_q8.c,fc_q8.c,fc_q8pc.c}`。

- **FC int8 类型矩阵**（`fc_q8.c`）：neuron 支持 `QUANT8_ASYMM_SIGNED`(zp0) 与 `QUANT8_ASYMM`(zp128) 同类型
  输入/权重/输出（逐张量）；**逐通道权重 `TENSOR_QUANT8_SYMM_PER_CHANNEL` 被本机 NNAPI 验证拒绝**
  （FC filter 必须与输入同类型，Android 16 实现不支持 FC per-channel）。
- **int8 图速度**（同 fp32 图结构，FC 走 signed int8 + QUANTIZE/DEQUANTIZE 衔接）：
  - part1n_q8：15.87 ms/iter（fp32 11.20）——小 FC 段 int8 反而慢（量化/反量化开销+小算子非瓶颈）
  - part2_q8：**7.03 ms/iter**（fp32 21.14，约 3× 加速）
  - 合计 ~23 ms/层（0.5B 24 层 ≈ 0.55 s/token），仍远慢于 llama.cpp CPU
- **int8 精度不可接受**（逐张量 W8A8）：part1n attn maxdiff 0.0092（值域 ~0.02–0.4），part2 out maxdiff 0.091
  （≈10–30% 相对误差）。numpy 精确模拟同量化方案得到同量级误差（attn 0.012 / out 0.174）→ 方案固有：
  权重/激活离群值压缩动态范围；需 per-channel 权重（NNAPI FC 不支持）或 SmoothQuant 类通道缩放/
  多 token 激活校准改善。

## 15. fp16 FC 基准（2026-12-27 续）

`fc16.c`：真实 Wo `[1,896]×[896,896]`，单算子 neuron：
- fp32：2.65 ms/iter，与参考差 1.0e-7（说明 neuron fp32 FC 本身是精确的）
- **fp16：0.92 ms/iter（2.9× 快）**，误差 7.6e-5 —— 精度好且比 int8 逐张量方案更稳
- 意味着 fp16 很可能是 NNAPI/neuron 上单 token 的精度-速度最佳点（权重 2B/参数，3B 全 fp16 ≈ 7.5GB 偏大，
  可能需 int8+平滑或混合精度）。

