# 项目说明

端侧多模态 LLM 实验：Android App 内嵌 llama.cpp（JNI）跑 Qwen2.5-VL-3B 做本地视觉问答。
两台测试机：

- Honor X60 GT（骁龙 8+ Gen 1 / Adreno 730 / 12 GB）：Adreno + Turnip Vulkan 加速视觉编码（`-PvqaBundledLoader=ON`）
- vivo X80（V2183A，天玑 9000 / Mali-G710 / 12 GB / Android 16）：系统 Vulkan，视觉编码走 CPU

实测数据与排查记录在 `docs/实测记录-vivo-x80.md`；部署/构建见 `docs/DEPLOY.md`。

## 访问手机

vivo X80（当前主力）：USB adb，直接 `adb shell` / `adb install` / `adb logcat`。

- 屏幕熄灭 vivo 会断 adb：`adb shell "svc power stayon true; settings put system screen_off_timeout 1800000"`
- adb 偶发 `offline` / 消失：`adb kill-server` 重来，或让用户解锁/重插 USB
- Git Bash 下 `adb push` 本地路径到 `/sdcard/...`：加 `MSYS_NO_PATHCONV=1`
- 手机无 root，不要尝试 `su`。模型目录 `/sdcard/Android/data/com.ondevice.vqa/files/models/`
- 荣耀（Termux/SSH）备用：`ssh -p 8022 -i ~/.ssh/id_ed25519_phone u0_a242@192.168.1.4`（Wi-Fi，需 Termux `sshd` 在跑）

## 构建

```bash
export JAVA_HOME='D:\Tools\jdk-17'
export PATH="/d/Tools/android-sdk/cmake/3.22.1/bin:/d/Programming/MSYS2/MSYS2Install/mingw64/bin:$PATH"
cmd //c "D:\Tools\gradle\bin\gradle.bat :app:assembleDebug"
```

- 默认 `-PvqaKleidiai=OFF -PvqaSve=OFF`（实测对天玑 9000 无收益/更慢，勿开）
- Adreno 机型构建加 `-PvqaBundledLoader=ON`
- 改 llama_bridge.cpp 后重新编译约 2–6 分钟；vivo 每次 `adb install` 需用户在手机上确认密码

## 运行时调试属性（`adb shell setprop debug.vqa.<name> <v>`，重启 App 生效）

`vision_gpu`、`threads`、`threads_batch`、`ubatch`、`nbatch`、`ctx`、`flash`、`affinity`（如 `4-7`，大核 4–7）、`verbose`（逐 token 耗时）。详见 `docs/DEPLOY.md`。

## 测试注意事项

- 测速前：清后台（微信等）、屏幕常亮、确认 `dumpsys battery` 温度/电量、留意 `top` 里 camerahal/system_server/kswapd
- App 推理时会暂停相机预览（省 CPU），测量时不要反复杀 App/重启相机（vivo cameraHAL 曾卡死在忙循环）
- 已排除的方向不要重复尝试：KleidiAI（Q4_K 需 32B SVE，本机 16B）、SVE 编译（慢 ~2×）、绑大核（无效）、
  Mali 视觉编码 GPU（慢 7×）、投机解码（接受率 5–9%）
- 解码双峰（86–91 ↔ 200–320 ms/tok）与系统内存压力/后台服务有关，见实测记录

## 实验脚本约定

- `scripts/NN_名称.sh` ↔ `results/NN_名称.txt`，编号严格对应；一次性调参脚本不要留在仓库根目录
