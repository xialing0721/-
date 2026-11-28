# DeepSeek × VRChat AI 玩家

让 DeepSeek 驱动的 AI 角色在 VRChat 里聊天、移动、独立玩游戏。

- 完整方案规划：[`docs/PLAN.md`](docs/PLAN.md)
- 核心思路：**大模型只做"想"（低频高层意图），本地逻辑负责"手"（每帧输入）**。
  DeepSeek 掉线/超时时，游戏插件用自己的规则继续玩。

## 快速开始

```bash
pip install -r requirements.txt
```

离线模拟（不需要 VRChat，也不需要 API Key）：

```bash
python -m vrc_ai.main --mock --tag --seconds 20
```

接入真实 VRChat（先在游戏内 Action Menu → Options → OSC → Enabled）：

```bash
export DEEPSEEK_API_KEY=sk-xxxx
python -m vrc_ai.main
```

运行测试：

```bash
python -m pytest -q tests
```

## 环境变量

| 变量 | 默认值 | 说明 |
|---|---|---|
| `DEEPSEEK_API_KEY` | 空 | 不填则只用本地规则（仍可玩游戏，不能聊天） |
| `DEEPSEEK_MODEL` | `deepseek-chat` | 也可用 `deepseek-reasoner`（慢，适合非实时规划） |
| `DEEPSEEK_TIMEOUT` | `8` | 单次请求超时（秒） |
| `DEEPSEEK_MAX_CALLS_PER_MIN` | `20` | 本地限流 |
| `VRC_OSC_SEND_PORT` / `VRC_OSC_RECV_PORT` | `9000` / `9001` | VRChat OSC 端口 |
| `VRC_AI_PERSONA` | 友好 AI | 角色人设 |
| `VRC_AI_MOCK` | `0` | `1` = 离线模拟 |

## 添加新游戏

在 `vrc_ai/games/` 新建插件，继承 `GamePlugin`，实现 `detect / fallback_intent / tick`（可选 `summarize`），
然后加入 `games/__init__.py` 的 `PLUGINS` 列表（放在 `IdleWander` 前面）。参考 `tag_game.py`。

## 注意

- 真实环境下视觉（识别玩家位置）需要接入屏幕识别模块，`Perception.update` 目前是空实现，见方案第 2/6 节。
- 防卡死依赖 Avatar 回传 `VelocityX/VelocityZ`；收不到时自动关闭该功能。
- Kill switch：在 Avatar 上添加 bool 参数 `AI_Enabled`，关掉即停止所有输入。
- 请在简介/聊天框中注明这是 AI 控制的角色，并遵守 VRChat 服务条款。
