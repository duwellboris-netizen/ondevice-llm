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
| 手机 | Android 8.0+，arm64-v8a | 实测 Honor X60 GT（骁龙 8+ Gen 1 / 12 GB） |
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

> 说明：CMake 里做了两处手机端关键优化，改构建脚本时不要去掉——
> `-O3`（Debug 变体默认 `-O0`，llama.cpp 会慢几十倍）和
> `GGML_CPU_ARM_ARCH=armv8.2-a+dotprod+i8mm+fp16`（交叉编译默认只开基线 NEON）。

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

## 7. 实测性能（骁龙 8+ Gen 1，CPU-only 本地引擎）

| 图像 token | 图像编码 | 首字 TTFT | 总耗时 |
|---|---|---|---|
| 128 | ~8.8 s | ~15 s | ~16 s |
| 32（App 默认，实际约 24） | ~1.6 s | 3.7–4.3 s | 6.4–7.2 s |

- 视觉编码是主要成本，在 CPU 上随图像 token 近似线性（约 60 ms/token）；
- 文本解码约 120–130 ms/token（约 8 tok/s）；
- 24 个图像 token 足以描述"钢笔在笔记本上、旁边有杯子"这类内容，读小字再调大；
- 提高速度的下一步是 Vulkan 后端（Adreno 730），见路线图。

## 8. 常见问题

| 现象 | 原因 / 处理 |
|---|---|
| 状态栏一直「加载引擎…」 | 模型文件名不对：主模型不能以 `mmproj` 开头，两个文件都要在 `files/models/` |
| 第一次拍照很慢 | 模型加载 + 首次编码；之后每帧稳定 |
| 应用被系统杀 / 推理时闪退 | 内存不足：3B Q4 + mmproj 约 2.5 GB，建议 8 GB 以上机型，先关掉其他大内存应用 |
| APK 装不上 `INSTALL_FAILED_ABORTED` | 手机锁屏时安装会被拒绝，解锁后重试 |
| 编译报 `mtmd_tokenize_from_parts` 不存在 | llama.cpp 版本不符，执行 `bash scripts/setup_llama_cpp.sh` 固定到 b12855 |
