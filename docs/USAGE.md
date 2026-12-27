# 使用教程（用现成 APK 在手机上跑起来）

不需要编译，只要装 APK + 放模型（约 2.5 GB）即可在 Android 手机上本地「看图说话」。

## 1. 你需要

| 项 | 要求 |
|---|---|
| 手机 | Android 8.0+，arm64（8 GB 内存以上；实测 Honor X60 GT、vivo X80 12 GB） |
| 存储 | 约 3 GB 空闲 |
| 电脑 | 用于下载模型并通过 USB 推到手机（需要 adb；也可参考本页用数据线手动复制） |

## 2. 下载 APK

到 [Releases 页面](https://github.com/duwellboris-netizen/ondevice-llm/releases/latest) 下载
`ondevice-vqa-v0.2.0.apk`（约 42 MB）。

> 也可以从源码构建（`gradle :app:assembleDebug`），见 [`DEPLOY.md`](DEPLOY.md)。

## 3. 准备模型（二选一：下载工具 / 浏览器）

从 Hugging Face 仓库 `ggml-org/Qwen2.5-VL-3B-Instruct-GGUF` 下载两个文件：

| 文件 | 大小 | 作用 |
|---|---|---|
| `Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf` | ~1.79 GB | 主模型 |
| `mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf` | ~0.85 GB | 视觉编码器 |

```bash
# 国内建议用 hf-mirror 镜像
pip install -U huggingface_hub
huggingface-cli download ggml-org/Qwen2.5-VL-3B-Instruct-GGUF \
  --include "*Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf" "*mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf" \
  --local-dir models --endpoint https://hf-mirror.com
```

也可以直接用浏览器在 https://huggingface.co/ggml-org/Qwen2.5-VL-3B-Instruct-GGUF 点下载（或
https://hf-mirror.com/ggml-org/Qwen2.5-VL-3B-Instruct-GGUF）。

## 4. 安装 APK 并放入模型

手机打开「开发者选项 → USB 调试」，USB 连接电脑后：

```bash
adb install -r ondevice-vqa-v0.2.0.apk

# 建立模型目录（装完 APK 后目录才会出现）
adb shell mkdir -p /sdcard/Android/data/com.ondevice.vqa/files/models

# 推模型（Git Bash 下请加 MSYS_NO_PATHCONV=1，避免 /sdcard 被当成 Windows 路径）
adb push Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf /sdcard/Android/data/com.ondevice.vqa/files/models/
adb push mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf /sdcard/Android/data/com.ondevice.vqa/files/models/
```

检查文件到位：

```bash
adb shell ls -la /sdcard/Android/data/com.ondevice.vqa/files/models/
```

不想用 adb 的话：先启动一次 App（让目录生成），再用数据线 MTP / 文件管理器把两个 gguf 复制到
`内部存储/Android/data/com.ondevice.vqa/files/models/`（Android 11+ 部分文件管理器看不到
`Android/data`，用电脑 MTP 打开即可）。

## 5. 运行

打开 **端侧视觉问答**（桌面图标）：

1. 首次启动点「允许」相机权限；
2. 状态栏显示「加载引擎…」（加载模型约 5–15 s），随后显示 **`引擎: 本地 llama.cpp`**；
3. 自动拍一帧 → 显示拍摄画面快照、回答、以及 **首字延迟 / 总耗时 / 字数**；
4. 底部按钮：
   - **重拍**：再拍一帧并重新推理
   - **连续**：每帧完成后约 1.5 s 自动拍下一帧
   - **语音**：用系统离线 TTS 朗读回答（新回答会打断旧的）

回答和指标会同时在后台记录到
`/sdcard/Android/data/com.ondevice.vqa/files/metrics.txt`（每行 `epoch_ms ok ttft=.. total=.. chars=..`）。

## 6. 验证是否本地推理

- 状态栏显示 `引擎: 本地 llama.cpp` = 本地推理 ✅
- 如果显示 `引擎: HTTP http://127.0.0.1:8080` = 没找到模型（回落本机 llama-server），请检查：
  - 两个 gguf 都在 `files/models/` 下
  - 主模型文件名**不能**以 `mmproj` 开头
  - 文件名以 `.gguf` 结尾

图像和推理都完全在本机完成，不会上传到云端。

## 7. 性能预期（Qwen2.5-VL-3B Q4_K_M，默认 64 图像 token）

| 手机 | 首字 TTFT | 整帧耗时 | 说明 |
|---|---|---|---|
| Honor X60 GT（骁龙 8+ Gen 1, Adreno 730） | ~4.1 s | ~6.0 s | 视觉编码走 GPU（Turnip） |
| vivo X80（天玑 9000, Mali-G710） | ~6 s | ~7–8 s | 全 CPU；清后台、屏幕常亮时最好 |

- 首帧会比后续帧多 1–2 s（模型加载/首次编译）；
- 手机发热或内存紧张时变慢（vivo 上实测可能慢到 2–3 倍），建议清后台、插电使用；
- 每多输出 10 个字约多 1 s（解码约 90–120 ms/token），回答越长越慢。

## 8. 常见问题

| 现象 | 处理 |
|---|---|
| 装 APK 提示「未知来源」 | 设置里允许当前文件管理器/浏览器安装未知应用 |
| 启动后一直「加载引擎…」 | 模型文件名或目录不对（见第 6 节）；模型文件被截断（检查大小） |
| 推理时闪退 | 内存不足：关掉微信等大内存应用；需 8 GB 以上机型 |
| 拍照没反应/黑屏 | 确认相机权限已给；重启 App |
| 回答很慢 | 见第 7 节：关后台、插电、避免边拍视频边跑 |
| 只想试 HTTP 模式 | 把 `files/models` 改名，在 Termux 里跑 `llama-server`（命令见 `DEPLOY.md` 第 6 节） |
