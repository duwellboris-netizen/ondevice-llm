# 部署指南（从零到手机跑起来）

目标：在自己的 Android 手机上构建并运行 `com.ondevice.vqa`——相机自动拍照、本地多模态模型
（Qwen2.5-VL-3B）看图说话，带连续模式、语音播报和延迟指标。

App 支持两种推理后端，启动时自动选择：

| 后端 | 触发条件 | 说明 |
|---|---|---|
| 本地 JNI | `files/models/` 下有模型 | llama.cpp 编进 APK，进程内推理，不依赖 Termux |
| HTTP | 没有模型文件 | 请求本机 `127.0.0.1:8080` 的 llama-server（需 Termux 常驻服务） |

---

## 1. 环境要求

| 项 | 版本 | 说明 |
|---|---|---|
| 手机 | Android 8.0+，arm64-v8a | **目标机型：vivo X80（天玑 9000 / Mali-G710 / 12 GB / Android 16）**；Honor X60 GT（Adreno 730）为早期测试机 |
| JDK | 17 | Gradle 需要 |
| Android SDK | platform 35、build-tools 35.0.0 | |
| NDK | 27.2.12479018 | 交叉编译 llama.cpp |
| CMake | 3.22.1 | sdkmanager 安装即可 |
| 磁盘 | 源码 + 构建约 4 GB | llama.cpp 原生库编译产物较大 |

安装 SDK 组件：

```bash
sdkmanager "platforms;android-35" "build-tools;35.0.0" "ndk;27.2.12479018" "cmake;3.22.1"
```

## 2. 拉代码与依赖

```bash
git clone https://github.com/duwellboris-netizen/ondevice-llm.git
cd ondevice-llm

# llama.cpp 不随仓库分发（体积大），按固定版本拉取（b12855）
bash scripts/setup_llama_cpp.sh
```

Vulkan 编译用的 `Vulkan-Headers` / `SPIRV-Headers` 由同一脚本按固定 commit 拉取到 `third_party/`；
`third_party/spirv-prefix`（SPIRV-Headers 的 CMake 安装副本）随仓库提供。

在 `local.properties` 写入 SDK 路径（或直接在 Android Studio 里打开项目）：

```
sdk.dir=/path/to/Android/Sdk
```

## 3. 模型

需要两个 GGUF 文件（合计约 2.5 GB）：

| 文件 | 大小 | 说明 |
|---|---|---|
| `Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf` | ~1.7 GB | 主模型 |
| `mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf` | ~0.8 GB | 视觉投影（图像编码器） |

来源：Hugging Face 仓库 `ggml-org/Qwen2.5-VL-3B-Instruct-GGUF`（国内可用 `hf-mirror.com` 镜像）：

```bash
huggingface-cli download ggml-org/Qwen2.5-VL-3B-Instruct-GGUF \
  --include "*Q4_K_M.gguf" "*mmproj*Q8_0.gguf" --local-dir models \
  --endpoint https://hf-mirror.com
```

## 4. 构建 APK

```bash
# 首次构建要编 llama.cpp + mtmd，约 5–10 分钟
gradle :app:assembleDebug
# 产物：app/build/outputs/apk/debug/app-debug.apk
```

用 Android Studio 打开也一样（Build → Build APK(s)）。

可选构建开关（gradle 属性）：

| 属性 | 默认 | 说明 |
|---|---|---|
| `-PvqaBundledLoader=ON` | OFF | 链接随包的 Turnip + 通用 Vulkan loader（**Adreno 老驱动机型需要**；Mali 机型用系统 Vulkan） |
| `-PvqaKleidiai=ON` | OFF | 启用 KleidiAI 内核（需 32 字节 SVE，实测对天玑 9000 的 Q4_K 无效） |
| `-PvqaSve=ON` | OFF | ARM SVE/SVE2/bf16 编译（实测天玑 9000 更慢，不推荐） |

> Windows 下若报 `JAVA_HOME is not set`，先设置 `JAVA_HOME`（JDK 17）；
> 若 shader 生成器配置阶段报找不到 Ninja，把 SDK 的 `cmake/3.22.1/bin`（含 ninja）
> 和 Mingw 的 gcc 加入 PATH。

> 说明：CMake 里做了两处手机端关键优化，改构建脚本时不要去掉——
> `-O3`（Debug 变体默认 `-O0`，llama.cpp 会慢几十倍）和
> `GGML_CPU_ARM_ARCH=armv8.2-a+dotprod+i8mm+fp16`（交叉编译默认只开基线 NEON）。

### Vulkan / Turnip / Mali

运行时按 GPU 自动选择（`llama_bridge.cpp` 的 `is_adreno_gpu()`）：

| GPU | Vulkan loader | 视觉编码器 | 说明 |
|---|---|---|---|
| Adreno（如骁龙 8+ Gen 1） | 随 APK 打包的通用 loader + Mesa Turnip（`-PvqaBundledLoader=ON`） | **GPU**（8.1 s → 2.5 s） | 系统 Adreno 驱动只报 Vulkan 1.1，ggml 量化 shader 编不过 |
| Mali（如天玑 9000 的 Mali-G710） | 系统 `libvulkan.so`（默认构建） | **CPU** | 实测 Mali Vulkan 视觉编码 23–39 s，比 CPU 慢 7 倍；且注册 Vulkan 后 CPU 解码也变慢 |

- 系统 Adreno 驱动（Honor ROM）只报 Vulkan 1.1，ggml 的量化 matmul shader 编译/链接失败
  （`Failed to link shaders` / `ErrorUnknown`），所以不能用系统 `libvulkan.so`。
- `app/src/main/jniLibs/arm64-v8a/` 下需要这些文件（构建 APK 时会一起打包）：
  `libvqa_vulkan.so`（通用 Vulkan loader，SONAME 已改）、`libvulkan_freedreno.so`（Turnip ICD，
  已 `patchelf --add-needed libturnip_wsi_stub.so`）、`libdrm.so`、`libandroid-shmem.so`、
  `libzstd.so`、`libc++_shared.so`。
- `llama_bridge.cpp` 在运行时写 `files/freedreno_icd.json`，用绝对路径把 ICD 报给 loader；
  `libvqa.so` 静态链接 `libturnip_wsi_stub.so`，补齐 ICD 引用的 Wayland/X11/xshmfence 符号
  （Android 上永不调用，只为满足 BIND_NOW）。
- `scripts/setup_llama_cpp.sh` 会自动给 llama.cpp 打 `scripts/patches/llama-b12855-android-vulkan.patch`
  （Vulkan 1.1 兼容、初始化异常改为日志 + 返回 nullptr，避免抛异常穿透 JNI 导致闪退）。
- 想彻底关掉 Vulkan：把 `app/src/main/cpp/CMakeLists.txt` 里的
  `option(VQA_VULKAN ... ON)` 改成 `OFF`，并删掉 `jniLibs` 里的 Turnip 文件。

### 运行时调参（调试属性，重启 App 生效）

用 `adb shell setprop debug.vqa.<name> <value>`，设为空 `''` 或 `0` 恢复默认：

| 属性 | 默认 | 说明 |
|---|---|---|
| `vision_gpu` | 按 GPU | `1` 强制视觉编码走 GPU（调试用） |
| `threads` / `threads_batch` | 4 / 4 | llama 线程数 |
| `ubatch` / `nbatch` / `ctx` | 256 / 512 / 4096 | context 参数 |
| `flash` | auto | `0` 关 / `1` 开 Flash Attention |
| `affinity` | 无 | 绑核，如 `4-7`（大核 4–6=A710、7=X2） |
| `verbose` | 0 | `1` 时逐 token 打印解码耗时 |

推理期间会暂停 CameraX 预览（释放 cameraHAL 占用的 CPU，实测 TTFT 8.78 → 6.64 s）。

### FrameTrace（统一可观测性）

每帧推理结束后 App 向 `files/trace.jsonl` 追加一条 JSON：

- 阶段：`capture_ms`（快门）、`preprocess_ms`（JPEG 解码/旋转/缩放）、`native.{tokenize,chunk0,chunk1(图像),chunk2(文本),prompt,decode,first,total}_ms`、`ttft_ms`、`total_ms`、`chars`
- 资源快照 `res_s` / `res_e`：`avail_mb/low_mem/memavailable_mb/swapfree_mb/cached_mb`、
  `thermal`（PowerManager 热状态）、`batt_temp_c/batt_pct/plugged`、`load1/load5`、
  `minflt/majflt`（自身缺页）、`cpu_total/cpu_idle`（/proc/stat）、`big_mhz`（cpu4-7 频点）

PC 端分析（P50/P95/P99 + 慢帧按资源规则自动归因）：

```bash
adb exec-out cat /sdcard/Android/data/com.ondevice.vqa/files/trace.jsonl > trace.jsonl
python scripts/analyze_trace.py trace.jsonl --out results/07_frame_trace.txt
# 或一键采集 N 帧并分析：FRAMES=10 bash scripts/07_frame_trace.sh
```

## 5. 安装与放模型

```bash
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

模型放到 App 的外部私有目录（路径固定，启动时扫描这个目录）：

```bash
adb shell mkdir -p /sdcard/Android/data/com.ondevice.vqa/files/models
adb push Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf /sdcard/Android/data/com.ondevice.vqa/files/models/
adb push mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf /sdcard/Android/data/com.ondevice.vqa/files/models/
```

如果直接 `adb push` 报权限错误（部分系统禁止写 `Android/data`），中转一下：

```bash
adb push *.gguf /sdcard/Download/
adb shell mv /sdcard/Download/*.gguf /sdcard/Android/data/com.ondevice.vqa/files/models/
```

## 6. 运行

打开 App，授予相机权限即可。启动后自动拍一帧，状态栏显示引擎类型：

- `引擎: 本地 llama.cpp` —— 进程内推理（模型加载约 5–10 s，状态栏会先显示「加载引擎…」）
- `引擎: HTTP http://127.0.0.1:8080` —— 没有模型文件时回落到常驻服务

底部开关：「语音」朗读回答；「连续」每帧完成后 1.5 s 自动拍下一帧。

指标写入 `/sdcard/Android/data/com.ondevice.vqa/files/metrics.txt`，格式
`<epoch_ms> ok ttft=.. total=.. chars=..`，用 `scripts/analyze_metrics.py` 统计。

### HTTP 模式（可选）

只想用常驻 llama-server 时，删掉（或改名）`files/models` 目录，然后在手机 Termux 里：

```bash
llama-server -m Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf \
  --mmproj mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf \
  -c 4096 -ngl 99 -t 4 -b 512 -ub 128 --port 8080 \
  --image-min-tokens 128 --image-max-tokens 128
```

## 7. 实测性能

### Honor X60 GT（骁龙 8+ Gen 1 / Adreno 730，本地引擎，同图第二帧）

| 配置 | 图像编码 | 首字 TTFT | 总耗时 | 文本解码 |
|---|---|---|---|---|
| 默认：64 token，视觉 GPU + 主模型 CPU | 1.3 s | 4.1 s | 6.0 s | 118 ms/token |
| 速度优先：32 token | 0.8 s | 2.7 s | 5.5 s | 117 ms/token |
| 画质优先：128 token，全层 GPU | 2.5 s | 7.1 s | 9.5 s | 105 ms/token |
| 对照：128 token，视觉 CPU | 8.1 s | 13.3 s | 15.9 s | 119 ms/token |

- 首帧会多约 1–2 s（Vulkan shader pipeline 编译、cache 冷）。
- 只把视觉编码器放 GPU：主模型小 batch prefill 在 Vulkan 上比 CPU 慢；要切回全层 GPU，
  把 `llama_bridge.cpp` 的 `load_model(model_path, 0, "CPU", true)` 改成
  `load_model(model_path, 99, "GPU")`（128 token 下这样更快）。
- 文本解码约 100–130 ms/token（8–10 tok/s），是端到端的主要成本；每多输出 10 token 约 +1.2 s。
- 改图像 token 数：`LocalVisionEngine.kt` 的 `imageMinTokens/imageMaxTokens`（32 / 64 / 128）。
- 投机解码（0.5B draft）已实现但默认关闭：draft 看不到图像，实测接受率仅 5–9%，
  端到端反而 10.5–12 s。要重测把 `LocalVisionEngine.USE_DRAFT` 改成 `true`，
  并把 `draft-0.5b.gguf` 放进 `files/models/`。

### vivo X80（天玑 9000 / Mali-G710，本地引擎，全 CPU + 暂停预览）

| 阶段 | 耗时（快态，清后台、屏幕常亮） |
|---|---|
| 图像编码（CPU） | 3.0–3.3 s |
| 图像 token 预填充（54 tok） | 1.4–1.6 s |
| 文本预填充（15 + 25 tok） | 0.4 + 0.8–1.1 s |
| prompt eval 合计 | 5.7–6.2 s |
| 文本解码 | 86–91 ms/tok |
| **TTFT / 总耗时** | **5.9–6.2 s / 7.0–7.2 s** |

- 视觉编码在 Mali 上走 CPU（GPU 更慢，见上）；暂停预览后比带预览快约 25–40%。
- 存在解码双峰（86–91 ms/tok ↔ 200–320 ms/tok），慢态时大核被压到 2.4/2.3 GHz 且系统内存吃紧、
  后台服务活跃；完整排查与结论见 `docs/实测记录-vivo-x80.md`。
- 编译选项 KleidiAI（`-PvqaKleidiai=ON`）与 SVE（`-PvqaSve=ON`）在 vivo 上实测均无收益或更慢，默认关闭。

## 8. 常见问题

| 现象 | 原因 / 处理 |
|---|---|
| 状态栏一直「加载引擎…」 | 模型文件名不对：主模型不能以 `mmproj` 开头，两个文件都要在 `files/models/` |
| 第一次拍照很慢 | 模型加载 + 首次编码；之后每帧稳定 |
| 应用被系统杀 / 推理时闪退 | 内存不足：3B Q4 + mmproj 约 2.5 GB，建议 8 GB 以上机型，先关掉其他大内存应用 |
| APK 装不上 `INSTALL_FAILED_ABORTED` | 手机锁屏时安装会被拒绝，解锁后重试 |
| 编译报 `mtmd_tokenize_from_parts` 不存在 | llama.cpp 版本不符，执行 `bash scripts/setup_llama_cpp.sh` 固定到 b12855 |
