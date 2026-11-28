# DeepSeek 接入 VRChat 方案规划

> 目标：让一个由 DeepSeek 驱动的 AI 角色在 VRChat 中 **能聊天、能移动、能独立玩游戏**，
> 并且 AI 的「玩游戏逻辑」与「聊天/大模型」解耦，即使大模型卡顿、断线，游戏行为依旧稳定运行。

---

## 1. 总体架构

```
┌──────────────────────────── 本机 (运行 VRChat 的 PC) ─────────────────────────────┐
│                                                                                   │
│   VRChat 客户端                                                                    │
│     ▲  OSC UDP:9000 (输入: 移动/跳跃/聊天框/Avatar参数)                              │
│     │  OSC UDP:9001 (输出: Avatar 参数回传)                                         │
│     ▼                                                                             │
│  ┌───────────────┐   ┌──────────────────────────────────────────────────────────┐  │
│  │  osc_io       │◄──┤                    AI 主进程 (asyncio)                     │  │
│  │ (OSC 收发)    │   │                                                          │  │
│  └───────────────┘   │  感知层 Perception      决策层 Brain           执行层     │  │
│                      │  ───────────────       ─────────────          ────────   │  │
│  ┌───────────────┐   │  · 屏幕截图/OCR  ──┐   ┌ 战略层(LLM, ~0.5Hz) ┐            │  │
│  │ 麦克风/扬声器 │──►│  · 语音识别 STT  ──┼──►│  DeepSeek → 意图JSON │            │  │
│  │ (虚拟声卡)    │◄──│  · OSC 参数回传  ──┘   ├ 战术层(状态机, 5Hz) ┤──► Actions ─┼──┤
│  └───────────────┘   │         │              ├ 反射层(规则, 20Hz)  ┤   (OSC输入)  │  │
│                      │         ▼              └──────────┬──────────┘            │  │
│                      │     Blackboard  (共享世界状态，所有层读写)                  │  │
│                      │                                                          │  │
│                      │  对话层 Chat：DeepSeek 生成回复 → 聊天框(144字) / TTS        │  │
│                      └──────────────────────────────────────────────────────────┘  │
└───────────────────────────────────────────────────────────────────────────────────┘
                                       │ HTTPS
                                       ▼
                         DeepSeek API (OpenAI 兼容)
                         https://api.deepseek.com
                         deepseek-chat / deepseek-reasoner
```

核心原则：**大模型只做"想"，不做"手"。**
LLM 输出的是低频的高层意图（例如 `{"goal": "chase", "target": "red_player"}`），
真正每帧的摇杆/跳跃输入由本地确定性逻辑完成。

---

## 2. VRChat 侧可用接口

| 能力 | 方式 | 说明 |
|---|---|---|
| 移动 / 转向 / 跳跃 | OSC `/input/Vertical` `/input/Horizontal` `/input/LookHorizontal` `/input/Jump` `/input/Run` | float `-1~1` 或 int `0/1`，需要持续发送，松开要发 0 |
| 聊天框 | OSC `/chatbox/input [str, bool send, bool notify]` | 最多 144 字符，有速率限制（建议 ≥1.5s/条） |
| 正在输入提示 | OSC `/chatbox/typing [bool]` | 生成回复时显示"…" |
| Avatar 表情/动作 | OSC `/avatar/parameters/<名称>` | 需要 Avatar 预先设置参数（如 `Emote` int） |
| 状态回传 | 监听 UDP 9001 | 回传 Avatar 参数，如 `VelocityX`、`Grounded`、`AFK` 等 |
| 视觉 | 屏幕截图（mss）+ OCR / 本地 YOLO / 视觉大模型 | VRChat 无官方世界状态 API，只能"看屏幕" |
| 听觉/说话 | 虚拟声卡（VB-Cable）+ STT（faster-whisper）/ TTS（edge-tts 等） | 把 TTS 输出接到 VRChat 麦克风输入 |

> 需在 VRChat 中打开：Action Menu → Options → OSC → Enabled。

---

## 3. DeepSeek 接入

* API 与 OpenAI 格式兼容：`POST https://api.deepseek.com/chat/completions`，`Authorization: Bearer $DEEPSEEK_API_KEY`。
* 模型选择：
  * **对话、战略决策** → `deepseek-chat`（延迟低，支持 JSON 输出 `response_format: {"type":"json_object"}`）。
  * **复杂解谜/长期规划**（可选，非实时）→ `deepseek-reasoner`。
* （2026-11 更新）当前模型为 `deepseek-flash`（支持图片输入）与 `deepseek-v4-pro`，`deepseek-chat` 为关闭思考的 flash。
  线上测试中 flash 能直接从截图读出名牌、左右位置、远近和提示文字（约 1 秒/张），可作为 OCR 的补充。
* 早期方案（仍保留为默认的本地方案）：先用 OCR / 目标检测把画面转成文字描述，
  再交给 DeepSeek；或者把视觉模块换成任意视觉模型，输出统一写入 Blackboard。
* 调用策略：
  * 全部异步、带超时（默认 8s），失败时 **保留上一个意图**，游戏逻辑不中断。
  * 战略层节流：最短 2s 一次，只在"局势变化"或"当前意图完成/失败"时触发。
  * Prompt 中只放压缩后的状态摘要（≤ 1–2k token），控制费用和延迟。
  * 利用 DeepSeek 的上下文硬盘缓存：系统提示词固定放在最前面，可显著降低成本。

---

## 4. AI 玩游戏的独立逻辑（重点）

### 4.1 三层决策

| 层 | 频率 | 实现 | 职责 | 依赖 LLM? |
|---|---|---|---|---|
| 反射层 Reflex | 20 Hz | 纯规则 | 防卡死（速度为 0 持续 2s → 后退+转向）、躲避、急停 | 否 |
| 战术层 Tactics | 5 Hz | 每个游戏一个状态机 / 行为树 | 把意图拆成动作：追人=朝目标转向+前进，逃跑=反向+冲刺 | 否 |
| 战略层 Strategy | ~0.5 Hz | DeepSeek | 读状态摘要，决定"现在应该做什么"，输出意图 JSON | 是 |

**优先级**：反射层 > 战术层 > 战略层。反射层可以随时打断执行。

### 4.2 意图（Intent）协议

LLM 只能从游戏插件声明的意图白名单中选择，输出严格 JSON：

```json
{"intent": "flee", "args": {"from": "tagger"}, "say": "别抓我！", "reason": "鬼离我只有3米"}
```

* `intent`：必须在当前游戏插件的 `intents` 列表里，否则丢弃并回落到默认意图。
* `args`：意图参数，由插件校验。
* `say`：可选，会进入聊天框队列。
* `reason`：用于日志调试，不执行。

### 4.3 游戏插件（独立逻辑的载体）

每个游戏一个插件类，继承 `GamePlugin`，**插件本身就能完整玩游戏**，LLM 只是可选的"教练"：

```python
class GamePlugin:
    name: str
    intents: dict[str, str]          # 意图白名单 + 说明（会写进 prompt）
    default_intent: str              # 没有 LLM 时的默认意图

    def detect(self, bb) -> bool             # 根据画面/世界名判断是否在玩这个游戏
    def summarize(self, bb) -> str           # 给 LLM 的状态摘要
    def fallback_intent(self, bb) -> Intent  # 本地规则版决策（LLM 不可用时）
    def tick(self, bb, intent) -> Action     # 战术层：意图 → 本帧动作
```

内置示例：
* `IdleWander`：没有识别到游戏时，随机漫步 + 社交（看到人就靠近、打招呼）。
* `TagGame`（捉迷藏/鬼抓人）：根据"我是不是鬼"在 `chase / flee / hide / wander` 之间切换。

新增一个游戏 = 新建一个插件文件，不需要改主循环。

### 4.4 主循环时序

```
每 50ms  : perception.update(bb) → reflex.check(bb) → [若触发] 执行反射动作
每 200ms : plugin.tick(bb, current_intent) → actions.apply()
每 2s+   : 若 (局势变化 or 意图完成 or 超时) 且 无进行中的请求:
              异步请求 DeepSeek → 校验 → 更新 current_intent
           若请求失败: current_intent = plugin.fallback_intent(bb)
```

### 4.5 安全与稳定

* **Kill switch**：OSC 参数 `/avatar/parameters/AI_Enabled`（Avatar 上做个开关）或本地热键，立刻停止所有输入并归零。
* **看门狗**：主循环卡住 >1s 自动发送全部输入归零。
* **聊天过滤**：LLM 输出进入聊天框前做长度裁剪、敏感词过滤、速率限制。
* **成本控制**：每分钟最大调用次数、每日 token 上限。

---

## 5. 合规提示

* VRChat 允许使用 OSC，但请遵守 VRChat 服务条款与社区准则：
  在个人简介/聊天框中**明确标注这是 AI 控制的角色**，不要用于刷屏、骚扰、挂机刷时长或多开。
* 进入他人房间/公共世界前确认对方接受 AI 角色；优先在自己的私人实例测试。
* 不要录制/上传他人语音到第三方服务而不告知（STT 若用云端服务需注意）。

---

## 6. 实施路线图

| 阶段 | 内容 | 产出 / 验收 |
|---|---|---|
| P0 基础通信（1–2 天） | OSC 收发、聊天框、移动输入、Kill switch | 能用脚本让角色走一圈并在聊天框说话 |
| P1 DeepSeek 对话（2–3 天） | DeepSeek 客户端、对话记忆、聊天框分段输出 | 在聊天框和 AI 文字对话 |
| P2 独立游戏逻辑（3–5 天） | Blackboard、三层决策、插件框架、IdleWander | 断网时也能自主漫步、防卡死 |
| P3 感知（1 周） | 屏幕截图 + OCR/YOLO、STT 语音输入、TTS 语音输出 | 能"看到"附近玩家、听懂语音 |

> **进度**：P0–P3 已完成，并接入 AnyaDance VR 全身；真实 DeepSeek 线上测试 18/18 通过（见 `live_test_report.md`）。
> 视觉：名牌 OCR → 方向/距离 → 平滑跟踪 + 转向推算，鬼抓人提示文字识别，校准工具。
> 语音：能量 VAD 分句 → faster-whisper（简体中文）→ 对话；Edge TTS / pyttsx3 / espeak → 虚拟声卡；半双工防自听。
| P4 具体游戏（每个 2–5 天） | TagGame 等插件 + 针对性视觉识别 | 能在指定世界完整玩一局 |
| P5 优化 | 延迟、成本、日志回放、提示词调优 | 平均决策延迟 <2s，每小时费用可控 |

---

## 7. 代码结构（本仓库）

```
vrc_ai/
  config.py          配置（环境变量）
  osc_io.py          OSC 收发 + 输入归零
  deepseek.py        DeepSeek 异步客户端（JSON 模式、超时、限流）
  blackboard.py      共享世界状态
  intent.py          Intent / Action 数据结构与校验
  actions.py         Action → OSC 输入
  reflex.py          反射层（防卡死）
  strategist.py      战略层（调用 DeepSeek，失败回落）
  chat.py            对话层（聊天框队列、144 字分段、速率限制）
  perception.py      感知层：OSC 回传、模拟世界 MockPerception、屏幕视觉 ScreenPerception
  voice/             VAD（vad.py）、语音识别（stt.py）、语音合成（tts.py）、声卡（audio_io.py）、收发调度（voice_io.py）
  vision/            名牌 OCR（nameplates.py）、跟踪（tracker.py）、截屏、OCR 后端、校准工具
  vr_body.py         AnyaDance VR 全身：60Hz 姿态帧、摇杆移动、身体转向、注视、手势、驱动日志监听
  games/
    base.py          GamePlugin 基类
    idle_wander.py   默认漫步/社交
    tag_game.py      鬼抓人示例
  main.py            入口：asyncio 调度三层循环
scripts/live_test.py 真实 DeepSeek 线上测试（报告 docs/live_test_report.md）
tests/               离线单元测试（不需要 VRChat、不需要 API Key）
```

运行方式见根目录 `README.md`。
