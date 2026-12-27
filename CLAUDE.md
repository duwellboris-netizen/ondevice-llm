# 项目说明（给 Claude Code 的项目指引）

端侧多模态 LLM：Android App 内嵌 llama.cpp（JNI）跑 Qwen2.5-VL-3B，做本地「看图说话 / 视觉问答」。
主要文档：`README.md`（概览与结论）、`docs/DEPLOY.md`（构建部署）、`docs/USAGE.md`（用户使用教程）、
`docs/实测记录-vivo-x80.md`（vivo X80 实测与排查）。

## 目标设备

- **唯一开发目标：vivo X80**（V2183A / 天玑 9000 MT6983 / Mali-G710 / 12 GB / Android 16）。当前全 CPU：主模型与视觉编码都在 CPU；Mali 的 Vulkan 视觉编码实测慢 7.5×（弃用）；NPU（MediaTek APU）无可行开放路径：vendor 库不可直连，只能走 NNAPI（对 LLM 支持差）；ExecuTorch MediaTek 后端仅支持 D9300/D9400，不含 MT6983。见实测记录第 9 节。
- Honor X60 GT（骁龙 8+ Gen 1 / Adreno 730）为早期测试机，仅作历史参考，不再作为开发目标。

## 操作手机

- 主力走 USB adb：`adb devices` / `adb install` / `adb logcat` / `adb shell`
- vivo 熄屏会断 adb：`adb shell "svc power stayon true; settings put system screen_off_timeout 1800000"`
- adb 偶发 `offline`：`adb kill-server`，或让用户解锁/重插 USB
- Git Bash 下 `adb push` 到 `/sdcard/...`：加 `MSYS_NO_PATHCONV=1`
- 手机无 root，不要尝试 `su`；模型目录 `/sdcard/Android/data/com.ondevice.vqa/files/models/`
- 荣耀备用：`ssh -p 8022 -i ~/.ssh/id_ed25519_phone u0_a242@<手机IP>`（Wi-Fi，需 Termux `sshd` 在跑）

## 构建

- 需 JDK 17、Android SDK 35、NDK 27.2.12479018、CMake 3.22.1；C++/Kotlin 改动后 `gradle :app:assembleDebug`
- 默认 `-PvqaKleidiai=OFF -PvqaSve=OFF`（实测对天玑 9000 无收益/更慢，勿默认开启）
- Windows 下若报 `JAVA_HOME is not set` / 找不到 ninja：设置 `JAVA_HOME`，并把 SDK 的 `cmake/3.22.1/bin` 加入 PATH

## 运行时调试属性

`adb shell setprop debug.vqa.<name> <v>`（重启 App 生效）：`vision_gpu`、`threads`、`threads_batch`、
`ubatch`、`nbatch`、`ctx`、`flash`、`affinity`（如 `4-7`）、`verbose`。详见 `docs/DEPLOY.md`。

## 测试注意

- 性能数据统一用 FrameTrace：`files/trace.jsonl` → `python scripts/analyze_trace.py`（P50/P95/P99 + 慢帧归因）；采集脚本 `scripts/07_frame_trace.sh`
- 测速前：清后台、屏幕常亮、记录温度电量；留意 `top` 里 camerahal / system_server / kswapd
- 推理时 App 会暂停相机预览；不要反复杀 App/重启相机（vivo cameraHAL 曾卡死在忙循环）
- 不要再重复尝试已排除的方向：KleidiAI（Q4_K 需 32B SVE，本机 16B）、SVE 编译（慢 ~2×）、绑大核（无效）、
  Mali 视觉编码 GPU（慢 7×）、投机解码（接受率 5–9%）
- 解码双峰（86–91 ↔ 200–320 ms/tok）与系统内存压力/后台服务有关，见 `docs/实测记录-vivo-x80.md`

## 仓库约定

- 实验脚本 `scripts/NN_名称.sh` ↔ 结果 `results/NN_名称.txt`，编号严格对应
- 一次性调参脚本、构建日志、临时 APK 不要留在仓库根目录
- 不要把 API key / 密码写进任何入库文件
