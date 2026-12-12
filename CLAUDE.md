# 项目说明

端侧 LLM 推理实验。手机（Honor X60 GT，骁龙 8+ Gen 1 / Adreno 730 / 12GB）跑 Termux + llama.cpp，
Windows 通过 ADB + SSH 控制手机，不在这台机器上跑模型。

## 访问手机：只走 SSH，不要用 adb shell 碰 Termux

```bash
adb devices                                              # 应显示 device
adb forward tcp:8022 tcp:8022                            # 每次 USB 重插/重启后需重做
ssh -p 8022 -i ~/.ssh/id_ed25519_phone -o IdentitiesOnly=yes -o StrictHostKeyChecking=no u0_a242@localhost "命令"
```

- SSH 用户 `u0_a242`，端口 `8022`，**密钥免密已配好**，不要再设密码/拷密钥。
- `adb shell` 以 `shell` 用户运行，**读不到** `/data/data/com.termux/`，报 permission denied 是正常的，不是需要 root。
- 手机**没有 root**，不要尝试 `su`。

## 常见故障

| 现象 | 原因 | 处理 |
|---|---|---|
| `Connection refused` (8022) | Termux 应用被系统杀掉后 sshd 停了 | 手机上打开 Termux 执行 `sshd`，或让用户手动执行 |
| `Permission denied (publickey)` | 用错了用户名或没带 `-i` 密钥 | 用 `u0_a242` + `-i ~/.ssh/id_ed25519_phone` |
| adb push 路径变成 D:/... | Git Bash 路径转义 | 加 `MSYS_NO_PATHCONV=1` |
| scp 端口 | 大写 `-P 8022`（ssh 是小写 `-p`） | — |

## 手机上的目录

| 路径 | 内容 |
|---|---|
| `~/models/` | qwen2.5 0.5b-q4 / 1.5b-q4 / 1.5b-q8 (gguf) |
| `~/llama.cpp/build/bin/` | **CPU-only** 编译的 llama-cli / llama-bench 等（无 Vulkan） |
| `~/llama.cpp/build-vulkan/` | Vulkan 版（未编译或未验证） |
| `~/bench/` | 实验脚本 |
| `~/bench/results/` | 实验结果 |

## 实验脚本约定

- `scripts/NN_名称.sh` ↔ `results/NN_名称.txt`，编号严格对应。
- 脚本用 `tee -a` 累积到同一个结果文件；支持 `cpu|gpu|all` 模式参数。
- 推脚本后用 `scp -P 8022 ... .` 把结果拉回本地 `results/`。

## Claude Code 后端

本项目通过 FCC（Free Claude Code）代理使用 OpenRouter 免费模型，配置见 `docs/FCC配置记录.md`。
`~/.claude/settings.json` 的 `env` 里**不要**加 `ANTHROPIC_*`，否则 `fcc-claude` 拒绝启动。
