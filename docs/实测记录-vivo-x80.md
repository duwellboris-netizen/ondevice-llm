# vivo X80 迁移实测记录（2026-12-26）

设备：vivo X80（V2183A），天玑 9000（MT6983，1×X2 + 3×A710 + 4×A510），Mali-G710 MC10，12 GB，Android 16（SDK 36）。
App：同代码，`app-debug.apk` 重新编译后安装；模型 Qwen2.5-VL-3B Q4_K_M + mmproj Q8_0（从荣耀手机经 PC 中转，adb push 到 `/sdcard/Android/data/com.ondevice.vqa/files/models/`）。
连接：USB adb（荣耀的 USB adb 在本机失效，改用 vivo；账号/调试步骤同常规：开发者选项 → USB 调试）。

## 1. 基线：原 APK（Turnip 不兼容 → 自动回退全 CPU）

| 阶段 | 第 1 帧 | 第 2 帧 |
|---|---|---|
| 图像编码（CPU） | 4.35 s | 6.57 s |
| 图像 token 解码（CPU） | 1.81 s | 3.08 s |
| prompt eval | 8.69 s | 12.39 s |
| **TTFT** | **8.78 s** | **12.46 s** |
| 文本解码 | 154 ms/tok | 247 ms/tok |
| **总耗时** | **11.24 s** | **16.90 s** |

## 2. Mali 适配（改用系统 Vulkan）

改动：
- `CMakeLists.txt`：新增 `VQA_BUNDLED_VULKAN_LOADER`（默认 OFF，链接系统 `libvulkan.so`）；Adreno 需 Turnip 时用 `gradle -PvqaBundledLoader=ON`。
- `llama_bridge.cpp`：新增 `is_adreno_gpu()`（读 `ro.hardware.vulkan` / `ro.hardware.egl` / `/sys/class/kgsl`）；非 Adreno 时 `setup_vulkan_env()` 跳过 Turnip，直接用系统 Vulkan。

结果：`registered device Vulkan0 (Mali-G710 MC10)`，`mtmd_backends: using Vulkan0 backend` —— GPU 正常工作，但**比 CPU 慢 8 倍**：

| 阶段 | CPU 回退 | Mali Vulkan |
|---|---|---|
| 图像编码 | 4.3–6.6 s | **36–39 s** |
| 图像 token 解码 | 1.8–3.1 s | 3.7–4.1 s |
| 文本解码 | 154–247 ms/tok | 323 ms/tok（注册 Vulkan 后 CPU 解码也变慢） |

原因：Mali-G710 无 int dot / matrix cores（`ggml_vulkan` 日志 `int dot: 0 | matrix cores: none`），ggml-vulkan 视觉编码效率极差。
首次启动 mtmd 初始化约 90 s（驱动编译 shader），之后约 8 s。

## 3. 结论与当前规则

- **视觉编码走 GPU 只在 Adreno（Turnip）上成立**（荣耀：8.1 s → 2.5 s）。
- **Mali 上视觉编码走 CPU**：默认 `is_adreno_gpu()`；调试开关 `adb shell setprop debug.vqa.vision_gpu 1` 可强制 GPU（重启 App 生效）。
- 复测（2026-12-26 21:17，电量 20%、34.7°C，同样本默认配置）：Mali GPU 图像编码 **23.3 s**，CPU 3.1 s（7.5×）；注册 Vulkan 后主模型 CPU 解码 196 ms/tok vs 95 ms/tok。结论确认。

## 4. 推理期间暂停预览（cameraHAL 释放）

现象：`dumpsys cpuinfo` 显示 cameraHAL 常驻 ~125% CPU（CameraX 预览一直开着）。
改动：`MainActivity` 在 `ask()` 开始前 `pauseCamera()`（`cameraProvider.unbindAll()`），推理结束（成功/失败）
`startCamera(autoCapture=false)` 恢复预览。

同条件对比（CPU 视觉编码，默认 64 图像 token，电量 20%）：

| 阶段 | 暂停前 | 暂停后 |
|---|---|---|
| 图像编码 | 4.35 s | 3.10 s |
| 图像 token 解码 | 1.81 s | 1.20 s |
| prompt eval | 8.69 s | 6.58 s |
| **TTFT** | **8.78 s** | **6.64 s** |
| 文本解码 | 154 ms/tok | 95 ms/tok |
| **总耗时** | **11.24 s** | **8.26 s** |

## 5. 当前 vivo 配置与数据

默认：CPU 主模型 + CPU 视觉编码 + 4 线程 + 64 图像 token + 暂停预览。

- 最初（电量 20%、预览暂停后）：TTFT 6.64 s，总 8.26 s，文本解码 95 ms/tok。
- 干净状态（重启后、清后台、屏幕常亮，多次快态测量）：图像编码 3.0–3.3 s、图像 token 预填充 1.4–1.6 s、
  prompt eval 5.7–6.2 s、文本解码 **86–91 ms/tok**、**TTFT 5.9–6.2 s / 总 7.0–7.2 s**（比荣耀 118 ms/tok 快）。
- 慢态见第 7 节。

## 6. 编译层尝试（2026-12-27）

- **KleidiAI**（`GGML_CPU_KLEIDIAI=ON`，源码 v1.32.0 放 `third_party/kleidiai-src/`）：
  日志 `kleidiai: no compatible q4_k kernels found for CPU features mask 99` —— Q4_K 内核要求 SVE 32 字节
  （SVEI8MM），X2/A710 的 SVE 只有 128-bit（16 字节）；仅 q8_0 的 mmproj 进入 CPU_KLEIDIAI 缓冲（695 MiB），
  无可测提速。**对 Q4_K_M 无效**。
- **SVE 编译**（`-PvqaSve=ON` → `armv8.2-a+dotprod+i8mm+fp16+sve+sve2+bf16`）：
  干净交替 A/B：SVE 解码 173 ms/tok、图像编码 4.75 s、TTFT 8.13 s / 总 11.08 s；
  非 SVE 解码 91.5 ms/tok、图像编码 3.08 s、TTFT 5.88 s / 总 6.98 s。**SVE 版更慢（~2×）**，放弃。
  （ggml 的 SVE repack 内核按 256-bit 向量优化，128-bit SVE 下不如 i8mm NEON 内核。）
- **运行时参数**：加了 `setprop debug.vqa.{threads,threads_batch,ubatch,nbatch,flash,ctx,verbose,affinity}`，
  改完重启 App 生效，无需重装。

## 7. 解码双峰（2026-12-27 排查）

现象：同一配置连测，解码 86–91 ms/tok（快态）与 200–320 ms/tok（慢态）双峰，一旦变慢持续；
prefill 各阶段基本不变。

已排除：
- **线程落小核**：加 `debug.vqa.affinity=4-7`（4 个推理线程全部绑大核，`/proc/<pid>/task/*/status` 验证
  Cpus_allowed_list=4-7），慢态依旧（262–307 ms/tok）；慢态 top 显示 4 线程各 ~95% 都在跑。
- **缺页**：一帧 major fault 仅 +5，minflt 正常。
- **温控**：`dumpsys thermalservice` Thermal Status 0，CPU 54°C / 电池 35.9°C，cooling device 全 0。
- **cameraHAL**：预览开着时 camerahal 占 150–200%（vivo 系统预览很重），但推理暂停预览期间它归零；
  且 App 停止后 camerahal 立即归零。

慢态同时观察到的：
- 大核频率大多被压在 **2.4/2.3 GHz**（上限 2.85/3.05），偶尔到满频；快态基线疑为满频。
- 系统内存 11.0/11.4 GB 已满，swap(zram) 2.9 GB，`kswapd0` 16%、`system_server` 26–51%、
  `com.vivo.health` 瞬时 113% 在解码期间活动。
- App 自身：Native Heap 2.95 GB（权重 repack 拷贝）+ mmap 1.35 GB（模型文件页）。
- 同帧内逐 token 时间 85–380 ms 抖动（有快 token）。

初步结论：与**系统内存紧张 + 后台服务活动 + 大核频率被压低**叠加有关，不是单一代码问题。
下一步验证：vivo「性能模式」开启后复测；降低自身内存占用（如 n_ctx 4096→1024 省 KV ~108MB）。

## 8. 本记录对应的代码改动

- `app/src/main/cpp/CMakeLists.txt`：`VQA_BUNDLED_VULKAN_LOADER`（默认 OFF）、`VQA_SVE`、`VQA_KLEIDIAI`（默认 OFF）
- `app/src/main/cpp/llama_bridge.cpp`：`is_adreno_gpu()`、Mali 跳过 Turnip、视觉编码 GPU 条件、`debug.vqa.*` 调试属性、逐 token 计时
- `app/build.gradle.kts`：透传 gradle 属性 `vqaBundledLoader` / `vqaKleidiai` / `vqaSve`
- `app/src/main/java/com/ondevice/vqa/MainActivity.kt`：推理期间暂停预览

## 9. NPU 可行性核查结论（2026-12-27）

- 设备侧：`/vendor/lib64/` 有 APU 运行时（`libneuron_adapter_mgvi.so`、`libapusys*.so` 等），但不在
  `public.libraries.txt`；有 `android.hardware.neuralnetworks-shim-service-mtk`（MTK NNAPI shim）。
  → 第三方 App 只能经 **NNAPI** 触达 APU，无法直连 NeuroPilot。
- 工具链侧：ExecuTorch MediaTek 后端官方仅支持 D9300（MT6989）/ D9400（MT6991），**MT6983 不在支持列表**；
  NeuroPilot SDK 需登录门户、Linux 主机离线编译，无 Qwen2.5-VL 现成 recipe。
- NNAPI 对 LLM（动态 shape、KV cache、int4 权重、算子覆盖）支持差，厂商 shim 主要加速 CNN。
- 收益上限：解码受内存带宽限制约 1.1–1.9×；主要收益在 prefill/视觉/功耗，但工程投入数月。

**结论**：vivo X80（MT6983）上 NPU 路线关闭，不建议投入。若 NPU 是硬需求，需更换目标机型
（骁龙 8 Gen 3/8 Elite 走 QNN；天玑 9300/9400 走 ExecuTorch MediaTek 后端）。

> 2026-12-27 更新：继续探测发现 **NNAPI 可用的 `mtk-neuron_shim`（NPU）入口**，FC/元素级算子可执行，
> 但 REDUCE/MEAN/BATCH_MATMUL 不支持（LayerNorm/注意力无法上 NPU），只能混合执行；详见
> `docs/NPU探测-vivo-x80.md`。

