# ondevice-llm

端侧多模态 LLM 实验：在一台普通 Android 手机上跑 Qwen2.5-VL-3B，做本地「看图说话 / 视觉问答」，目标是最终做成自动拍照、本地推理的 App（对齐智能眼镜、机器人的视觉系统形态）。

## 硬件与环境

| 项 | 配置 |
|---|---|
| 手机 | Honor X60 GT，骁龙 8+ Gen 1，Adreno 730，12 GB |
| 运行时 | Termux + llama.cpp（CPU 构建 + Vulkan/Turnip 构建） |
| 模型 | Qwen2.5-VL-3B-Instruct Q4_K_M + mmproj Q8_0 |
| 远程控制 | Windows ↔ ADB + SSH（sshd 监听 8022） |

## 实验记录

| 编号 | 内容 | 入口 |
|---|---|---|
| 00 | 长文本推理 CPU vs GPU（上下文 2k/4k/8k，同 ubatch 交替对比） | `scripts/00_longtext_cpu_gpu.sh` |
| 01 | 单图 VQA 冒烟测试（llama-mtmd-cli，CPU/GPU） | `scripts/01_vlm_smoke.sh` |
| 02 | 图像 token 阶梯 128/256/512/1024/默认 | `scripts/02_image_tokens.sh` |
| 03 | 常驻 llama-server 端到端请求延迟 | `scripts/03_server_latency.sh` |
| 04 | App 连续 20 帧稳定性 / 热降频 | `scripts/04_app_stability.sh` |
| 05 | App 实拍下图像 token 档位（512/256/128）延迟-画质 | `scripts/05_image_tokens_app.sh` |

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

**稳定性（App 连续 21 次拍照问答，512 图像 token）**

- 21/21 成功，0 错误，adb 全程在线，设备未重启
- TTFT p50 16.5 s / p95 19.1 s；总耗时 p50 20.7 s / p95 22.6 s
- 约 8 分钟后进入降频档：TTFT 16.4 s → 19.0 s（+8%），维持不恶化
- 内存常驻 9.4 GB / 12 GB（3B Q4 + 512 token 上下文）

- 视觉编码是主要成本，随图像 token 近似线性增长（CPU ≈ 95 ms/token，GPU ≈ 22 ms/token）。
- 3B Q4 在 GPU 上解码约 7.4 token/s。

## Android App（走路骨架）

`app/` 是一个最小可用的 Android 应用：

- CameraX 后置相机，启动后自动拍一帧，可点「重拍」
- 「连续」开关：一帧完成 1.5 s 后自动拍下一帧（128 token 下约 8 s 一帧）
- 「语音」开关：用系统 TTS（离线中文）朗读最新回答，新回答打断旧的
- 把 JPEG 缩到最长边 1024，走 HTTP 流式请求本机 llama-server（`127.0.0.1:8080`）
- 界面显示拍下的那一帧快照 + 拍摄时间戳，回答与画面一一对应
- 界面显示首字延迟 TTFT、总耗时、输出字数；指标写入 App 外部目录 `metrics.txt`
- 引擎通过 `VisionEngine` 接口抽象，后续可替换 JNI/AAR 或 QNN

构建（Windows，无需 Android Studio）：

```bash
# 需要 JDK 17 + Android SDK（platform 35 / build-tools 35.0.0）
gradle assembleDebug
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

运行前在 Termux 启动常驻服务：

```bash
bash ~/bench/03_server_latency.sh start
```

## 目录结构

```
scripts/   实验脚本（编号 ↔ results 文件名）
results/   实验原始输出
assets/    测试素材
docs/      环境搭建与工具配置记录
```

## 路线图

- [x] CPU / GPU 基线 benchmark
- [x] 单图 VQA 打通（CLI + 常驻 HTTP 服务）
- [x] Android App 走路骨架：CameraX 自动拍照 → 本地推理 → 流式回答
- [x] 连续 20 帧稳定性与热降频基线
- [x] 连续视觉模式 + 语音播报（系统 TTS）
- [ ] 图像分辨率/回答长度的延迟-画质曲线
- [ ] 功耗与 30 分钟降频曲线
- [ ] NPU（QNN）推理引擎接入，与 llama.cpp 共用接口抽象
