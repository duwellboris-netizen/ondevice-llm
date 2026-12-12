# FCC（Free Claude Code）配置记录

## 是什么

FCC 是本机运行的**协议转换代理**：Claude Code 只说 Anthropic Messages 协议，FCC 把它翻译成各家 provider 的格式并转发，并支持失败自动切换备选模型。

```
Claude Code ──Anthropic 格式──> 127.0.0.1:8082 (FCC) ──各家格式──> OpenRouter / 智谱
```

## 启动与使用

```bash
fcc-server                        # 启动代理（Admin UI: http://127.0.0.1:8082/admin）
fcc-claude                        # 通过 FCC 启动 Claude Code（日常用法）
```

也可以双击桌面/开始菜单的 **Free Claude Code** 在后台常驻。

## 当前配置

**主模型**：`custom_3bb0ab592f564ce28a03b790e82f24a3/deepseek-flash`（DeepSeek 官方 Anthropic 端点，1M 上下文）

价格：非高峰 ¥1/¥4 每百万（输入/输出），高峰（工作日 9-12、14-18 点）翻倍。

**Fallback 链**（主模型失败时依次尝试）：

1. `open_router/nvidia/nemotron-3-ultra-550b-a55b:free`（免费）
2. `open_router/nvidia/nemotron-3.5-lightning:free`（免费）
3. `custom_78f9a79ad9d2484ead10bbac7619f6c3/glm-4-flash`（智谱免费兜底）

| Provider | 说明 |
|---|---|
| OpenRouter | 369 个模型可列，**免费额度只能用带 `:free` 的**（付费模型会 402） |
| 智谱（自定义 provider） | `https://open.bigmodel.cn/api/paas/v4`，OpenAI 格式，模型 `glm-4-flash` |
| NVIDIA NIM | 未配置（拿不到 key，已跳过） |

配置文件：`C:\Users\26908\.fcc\.env` + `fcc.db`（含 key，**不要外传**）

## 可用的免费强模型（实测）

| 模型 | 状态 |
|---|---|
| `open_router/nvidia/nemotron-3-ultra-550b-a55b:free` | ✅ 主力，带 reasoning |
| `open_router/nvidia/nemotron-3.5-lightning:free` | ✅ 备选 |
| `open_router/openrouter/free` | ✅ 自动路由 |
| `open_router/baidu/ernie-5.5-flash-preview:free` | ✅（1M 上下文） |
| `open_router/google/gemma-4-31b-it:free` | ⚠️ 常 429 限流 |
| `custom_.../glm-4-flash`（智谱） | ✅ 兜底 |
| `custom_.../glm-4.7-flash` | ⚠️ 常报 1305 过载 |

换模型：Admin UI → Model Config，或改 `.env` 里的 `MODEL=` 和 `MODEL_FALLBACKS=`。

## 关键约束

`~/.claude/settings.json` 的 `env` 块里**不能有 `ANTHROPIC_*` 变量**，否则 `fcc-claude` 会拒绝启动（检测到请求会被劫持）。当前已清空，只留 `effortLevel` 和 `theme`。

旧配置备份：`C:\Users\26908\.claude\settings.deepseek.backup.json`（deepseek 直连）。想回退就把备份覆盖回 `settings.json`，之后用普通 `claude`。

## 实测结论

- 端到端：`fcc-claude -p "..."` → 正常返回 ✅
- 工具调用：让它读文件并回答内容 → 正确 ✅
- 免费模型限流是常态（429 / 1305），fallback 链就是为此设的

## 注意事项

- 智谱 key 已在聊天记录中多次明文出现，建议去智谱后台重置后在 Admin UI 更新。
- OpenRouter key 同样在聊天里出现过，建议到 openrouter.ai/keys 轮换。
- FCC 以 AGPL-3.0 开源，本地代理 + 本地存 key 是其设计。日志和 db 都在 `~/.fcc/`。
