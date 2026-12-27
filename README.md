# ondevice-llm

端侧多模态 LLM 实验：在 Android 手机（当前目标机型 vivo X80）上跑 Qwen2.5-VL-3B，做本地「看图说话 / 视觉问答」，目标是最终做成自动拍照、本地推理的 App（对齐智能眼镜、机器人的视觉系统形态）。

## 快速开始（不想编译？）

1. 从 [Releases](https://github.com/duwellboris-netizen/ondevice-llm/releases/latest) 下载 `ondevice-vqa-v0.2.0.apk`
2. 下载两个模型文件（约 2.5 GB，见 `docs/USAGE.md` 第 3 节）
3. `adb install` APK，并把两个 `.gguf` 推到 `/sdcard/Android/data/com.ondevice.vqa/files/models/`
4. 打开 **端侧视觉问答**，允许相机权限，等「加载引擎…」完成后自动拍一帧给出回答

完整图文步骤、常见问题见 [`docs/USAGE.md`](docs/USAGE.md)。

## 硬件与环境

| 项 | 配置 |
|---|---|
| 手机（主要开发机） | **vivo X80**（V2183A），天玑 9000（MT6983），Mali-G710，12 GB，Android 16 |
| 早期测试机 | Honor X60 GT，骁龙 8+ Gen 1，Adreno 730，12 GB（历史数据保留，不再作为开发目标） |
| 运行时 | App 内嵌 llama.cpp（JNI，Vulkan：Adreno 用 Turnip / Mali 用系统驱动，失败回退 CPU）；Termux + llama-server 作为 HTTP 回退 |
| 模型 | Qwen2.5-VL-3B-Instruct Q4_K_M + mmproj Q8_0 |
| 远程控制 | Windows ↔ ADB（USB）；Honor 另可用 SSH（Termux sshd 8022） |

## 实验记录

| 编号 | 内容 | 入口 |
|---|---|---|
| 00 | 长文本推理 CPU vs GPU（上下文 2k/4k/8k，同 ubatch 交替对比） | `scripts/00_longtext_cpu_gpu.sh` |
| 01 | 单图 VQA 冒烟测试（llama-mtmd-cli，CPU/GPU） | `scripts/01_vlm_smoke.sh` |
| 02 | 图像 token 阶梯 128/256/512/1024/默认 | `scripts/02_image_tokens.sh` |
| 03 | 常驻 llama-server 端到端请求延迟 | `scripts/03_server_latency.sh` |
| 04 | App 连续 20 帧稳定性 / 热降频 | `scripts/04_app_stability.sh` |
| 05 | App 实拍下图像 token 档位（512/256/128）延迟-画质 | `scripts/05_image_tokens_app.sh` |
| 06 | vivo X80 运行时调参（setprop 扫描、分阶段计时、Mali/暂停预览/双峰记录） | `scripts/06_vivo_tuning.sh` |
| 07 | FrameTrace 全链路 trace（阶段耗时+资源快照，P50/P95/P99 与慢帧归因） | `scripts/07_frame_trace.sh` |

原始输出在 `results/`，文件名与脚本编号严格对应。04/05 是 PC 端脚本（走 adb/SSH 驱动手机），
03 的图像 token 档位可用 `IMG_TOKENS=128 bash 03_server_latency.sh start` 指定。

## 关键结论

**CPU vs GPU（Qwen2.5-1.5B，t=4）**

- GPU 的优势取决于 ubatch：上下文 2048 且 ub=256 时 pp 快 1.7 倍；4096 起 Turnip 被迫降 ub，优势消失；8192 只能 ub=64，CPU 反超 73%。
- 解码（tg）两者接近，GPU 略快但方差大，CPU 稳定。
- Turnip 稳定上限：`ubatch × 上下文 ≈ 0.5M`；超过 1M 必挂（device lost）。

**VLM 延迟（Qwen2.5-VL-3B，Vulkan，图像 512 token）**

| 场景 | 首字 TTFT | 总时长 |
|---|---|---|
| 新图（首次） | 16.7 s | 21.9 s |
| 同图（前缀缓存命中） | 0.28 s | 5.4 s |

**图像 token 档位（App 实拍，Vulkan）**

| 图像 token | 实际 prompt | TTFT | 总耗时 |
|---|---|---|---|
| 512 | 558 | 16.5 s | 19–22 s |
| 256 | 240 | 8.2 s | 9–13 s |
| 128 | 123 | 4.8 s | 6–7 s |

- 描述"人在做什么/大致环境"时 128 token 已够用，推荐 App 默认；读屏幕小字再切 512。
- 视觉编码成本与图像 token 近似线性，解码稳定 9.5 tok/s。

**App 内嵌引擎（JNI，同图第二帧）**

| 配置 | 图像编码 | prompt eval | TTFT | 总耗时 | 文本解码 |
|---|---|---|---|---|---|
| 默认：64 token，视觉 GPU + 主模型 CPU | 1.3 s | 4.1 s | 4.1 s | 6.0 s | 118 ms/token |
| 速度优先：32 token（同后端） | 0.8 s | 2.7 s | 2.7 s | 5.5 s | 117 ms/token |
| 画质优先：128 token，全层 GPU | 2.5 s | 7.1 s | 7.1 s | 9.5 s | 105 ms/token |
| 对照：128 token，视觉 CPU | 8.1 s | 13.3 s | 13.3 s | 15.9 s | 119 ms/token |

- 视觉编码放 GPU 收益最大（128 token 时 8.1 s → 2.5 s）；主模型小 batch prefill 在
  Vulkan 上反而比 CPU 慢，且 `ngl=0` 时 llama 仍会把权重放进 `Vulkan_Host` 缓冲，
  所以默认只把视觉编码器放 GPU，主模型用 CPU-only 设备列表加载。
- 文本解码 ~118 ms/token 是主要下限：每多输出 10 个 token 约多 1.2 s。
- 系统 Adreno 驱动只报 Vulkan 1.1，ggml 量化 matmul shader 编不过；改打包 Mesa Turnip
  （Vulkan 1.4）+ 通用 loader，并给 ICD 补 Wayland/X11 WSI 桩符号。
- 不依赖 Termux，模型放 `files/models/` 即走本地推理，否则回落 `127.0.0.1:8080`；Turnip
  加载失败时自动回退 CPU（视觉编码器同样）。
- 实测踩过的坑：Debug 变体默认 `-O0`（慢几十倍，需强制 `-O3`）；交叉编译默认只开基线 NEON（需 `GGML_CPU_ARM_ARCH=armv8.2-a+dotprod+i8mm+fp16`）。

**vivo X80（天玑 9000 / Mali-G710，2026-12-26 ~ 27）**

- 系统 Vulkan 可用（Mali-G710 识别为 Vulkan0），但视觉编码 GPU 实测 23–39 s，比 CPU（3–6.6 s）慢 7 倍 → Mali 上视觉编码走 CPU；只有 Adreno（Turnip）才用 GPU。调试开关 `setprop debug.vqa.vision_gpu 1` 可强制。
- 推理期间暂停 CameraX 预览（释放 cameraHAL 100–200% CPU）：TTFT 8.78 → 6.64 s，总耗时 11.24 → 8.26 s，文本解码 154 → 95 ms/tok。
- 干净状态（清后台、屏幕常亮）最好成绩：图像编码 3.0–3.3 s，文本解码 **86–91 ms/tok**，TTFT 5.9–6.2 s，总 7.0–7.2 s。
- 已排除的优化：KleidiAI（Q4_K 内核要求 32 字节 SVE，本机 16 字节）、SVE 编译（反而慢 ~2×）、绑大核 affinity（无效）；均保留为默认关闭的实验开关。
- 存在解码双峰（86–91 ↔ 200–320 ms/tok）：慢态时大核被压到 2.4/2.3 GHz、系统内存 11/11.4 GB 吃紧、kswapd/system_server 活跃；详见 `docs/实测记录-vivo-x80.md`。
- 设备选择规则：`is_adreno_gpu()`；默认链接系统 `libvulkan.so`，Adreno 需 `-PvqaBundledLoader=ON`。

**投机解码（Qwen2.5-0.5B-Instruct draft，K=4，贪心验证）**

| 配置 | 接受率 | 总耗时 | 文本解码 |
|---|---|---|---|
| 无投机（基线） | — | 6.0–6.6 s（预热帧） | 118 ms/token |
| 投机，draft 只喂文本 | 4/45（9%） | 10.5 s | 349 ms/token |
| 投机，draft 补 image_pad 占位对齐位置 | 3/61（5%） | 12.0 s | 386 ms/token |

- 0.5B draft 看不到图像内容，基本猜不中 3B 的图相关贪心输出。
- CPU 上目标模型 5-token 批量验证只省约 2.6×（311 ms vs 5×118 ms），按实测接受率算，
  需要接受率 >80% 才能回本；当前是净损失，代码保留为开关（`LocalVisionEngine.USE_DRAFT`），默认关闭。

**稳定性（App 连续 21 次拍照问答，512 图像 token）**

- 21/21 成功，0 错误，adb 全程在线，设备未重启
- TTFT p50 16.5 s / p95 19.1 s；总耗时 p50 20.7 s / p95 22.6 s
- 约 8 分钟后进入降频档：TTFT 16.4 s → 19.0 s（+8%），维持不恶化
- 内存常驻 9.4 GB / 12 GB（3B Q4 + 512 token 上下文）

- 视觉编码是主要成本，随图像 token 近似线性增长（CPU ≈ 95 ms/token，GPU ≈ 22 ms/token）。
- 3B Q4 在 GPU 上解码约 7.4 token/s。

## Android App（走路骨架）

`app/` 是一个最小可用的 Android 应用：

- CameraX 后置相机，启动后自动拍一帧，可点「重拍」；推理期间暂停预览、结束恢复（省 CPU）
- 「连续」开关：一帧完成 1.5 s 后自动拍下一帧（默认 64 token 下约 6 s 一帧）
- 「语音」开关：用系统 TTS（离线中文）朗读最新回答，新回答打断旧的
- 把 JPEG 缩到最长边 1024；引擎通过 `VisionEngine` 接口抽象，启动时自动选择：
  - **本地**：`files/models/` 下有模型 → 进程内 llama.cpp（JNI，`LlamaBridge` + `LocalVisionEngine`）
  - **HTTP**：没有模型文件 → 请求本机 llama-server（`127.0.0.1:8080`）
- 界面显示拍下的那一帧快照 + 拍摄时间戳，回答与画面一一对应
- 界面显示首字延迟 TTFT、总耗时、输出字数；指标写入 App 外部目录 `metrics.txt`
- **FrameTrace v1**：每帧一条 JSON（相机/预处理/native 各阶段耗时 + 内存/热/电池/负载/缺页/频点快照）写入 `files/trace.jsonl`，用 `scripts/analyze_trace.py` 出分位数与慢帧归因

完整部署步骤（环境、模型下载、构建、推模型、排错）见 [`docs/DEPLOY.md`](docs/DEPLOY.md)。

```bash
bash scripts/setup_llama_cpp.sh   # 拉取 llama.cpp b12855（不随仓库分发）
gradle :app:assembleDebug
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

## 目录结构

```
app/       Android App（Kotlin + CameraX + JNI + llama.cpp/mtmd）；jniLibs 随包 Turnip/loader
scripts/   实验脚本（编号 ↔ results 文件名）+ setup_llama_cpp.sh + patches/
results/   实验原始输出
assets/    测试素材
docs/      使用教程（USAGE.md）、部署指南（DEPLOY.md）、实测记录与 NPU 探测（vivo X80）、进展报告与环境记录
third_party/  构建依赖（llama.cpp / Vulkan-Headers / SPIRV-Headers 由脚本拉取，不随仓库；spirv-prefix 随仓库）
```

## 路线图

- [x] CPU / GPU 基线 benchmark
- [x] 单图 VQA 打通（CLI + 常驻 HTTP 服务）
- [x] Android App 走路骨架：CameraX 自动拍照 → 本地推理 → 流式回答
- [x] 连续 20 帧稳定性与热降频基线
- [x] 连续视觉模式 + 语音播报（系统 TTS）
- [x] llama.cpp 内嵌 JNI：去掉 Termux 依赖（CPU，TTFT ~3.8 s）
- [x] Vulkan 后端（Adreno 730，Turnip）加速图像编码（128 token 15.9 s → 9.5 s；默认 64 token ~6 s）
- [x] 投机解码实测（接受率 5–9%，净损失，默认关闭）
- [x] vivo X80（天玑 9000 / Mali）适配：系统 Vulkan、Mali 视觉编码走 CPU、推理暂停预览（TTFT 8.78 → 5.9–6.2 s）
- [x] 编译层/调度层排查：KleidiAI、SVE、绑核（均无收益/更慢，保留为开关）
- [ ] 图像分辨率/回答长度的延迟-画质曲线
- [ ] 功耗与 30 分钟降频曲线
- [ ] 解码双峰（系统内存压力 + 后台服务）的规避/验证
- [ ] NPU 接入：上游 Hexagon 后端需 v73+（Honor HTP v69，PR #34082 未合）；候选 ExecuTorch QNN（SM8450 已验证）或 GenieX，解码预期仅 1.1–1.9×
