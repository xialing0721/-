# DeepSeek × VRChat AI 玩家

让 DeepSeek 驱动的 AI 角色在 VRChat 里聊天、移动、独立玩游戏。

- 完整方案规划：[`docs/PLAN.md`](docs/PLAN.md)
- 核心思路：**大模型只做"想"（低频高层意图），本地逻辑负责"手"（每帧输入）**。
  DeepSeek 掉线/超时时，游戏插件用自己的规则继续玩。

## Windows 一键使用（推荐）

1. 打开 https://github.com/xialing0721/-/tree/claude/elegant-ramanujan-6xr3cg ，点绿色 **Code → Download ZIP**，
   解压到桌面（比如 `桌面\vrc-ai`）。
2. 双击 **`install.bat`**：自动安装 Python（如果没有）和所有依赖，然后按提示填写 DeepSeek 密钥、
   自己的 VRChat 名字、要开启的功能。设置保存在本机的 `.env` 文件里。
3. 打开 VRChat（建议私人房间，OSC 已启用），双击 **`selftest.bat`**：逐项实机检查并回答几个"看到了吗"的问题，
   最后生成 `selftest_report.txt`，把内容发给 Claude 即可（报告里没有密钥）。
4. 双击 **`start.bat`** 启动 AI，按 Ctrl+C 停止。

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

开启视觉（读取屏幕上的玩家名牌，判断玩家方向和距离）：

```bash
pip install -r requirements-vision.txt
python -m vrc_ai.main --vision
```

开启语音（听别人说话 → DeepSeek 回复 → 用语音说出来，同时发到聊天框）：

```bash
pip install -r requirements-voice.txt
python -m vrc_ai.main --voice --vision
```

开启 VR 全身（通过 AnyaDance 虚拟 VR 设备：头、双手、腰、双脚，能挥手、点头、指人、鼓掌、跳舞）：

```bash
python -m vrc_ai.main --vr-body --vision --voice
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
| `DEEPSEEK_MAX_CALLS_PER_MIN` | `40` | 本地限流（拟人模式每轮对话 1–2 次调用，加上战略层） |
| `VRC_OSC_SEND_PORT` / `VRC_OSC_RECV_PORT` | `9000` / `9001` | VRChat OSC 端口 |
| `VRC_AI_PERSONA` | 友好 AI | 角色人设 |
| `VRC_AI_MOCK` | `0` | `1` = 离线模拟 |
| `VRC_AI_VISION` | `0` | `1` = 开启屏幕视觉（同 `--vision`） |
| `VRC_HFOV` | `90` | 画面水平视角（度），用于把名牌横坐标换算成方向 |
| `VRC_NAMEPLATE_PX_1M` | `60` | 1 米外名牌在 1080p 下的像素高度，用于估算距离 |
| `VRC_TURN_RATE` | `90` | `LookHorizontal=1` 时每秒转多少度，用于两次识别之间推算方向 |
| `VRC_SELF_NAME` | 空 | 自己的名字，避免把自己识别成玩家 |
| `VRC_CAPTURE_WINDOW` | Windows 上为 `VRChat` | 直接截 VRChat 窗口（被其他窗口挡住也能截，最小化不行）；留空 = 截整块屏幕 |
| `VRC_CAPTURE_MONITOR` | `1` | 截哪块屏幕（找不到窗口或 `VRC_CAPTURE_WINDOW` 为空时） |

## 语音接线（Windows）

需要两条虚拟声卡线，例如 [VB-Audio](https://vb-audio.com/Cable/) 的 **VB-CABLE** 和 **VB-CABLE A+B**（都免费）：

```
AI 说话:  TTS ──► "CABLE Input"   ═══►  "CABLE Output"  ──► VRChat 麦克风
AI 听:    VRChat 声音输出 ──► "CABLE-B Input" ═══► "CABLE-B Output" ──► AI (Whisper)
```

1. VRChat 设置 → 音频 → 麦克风选 **CABLE Output**。
2. Windows 声音设置 → 应用音量和设备首选项 → VRChat.exe 的输出选 **CABLE-B Input**。
   （自己还想听：在"声音控制面板 → 录制 → CABLE-B Output → 属性 → 侦听"里勾选"侦听此设备"。）
3. 查看设备名并设置环境变量：

```bash
python -m vrc_ai.main --list-audio
```

只有一条虚拟线时（Windows）：AI 可以直接录耳机正在播放的声音来"听"，不需要 CABLE-B：
`VRC_LISTEN_DEVICE=loopback:XIBERIA`（`loopback:` 后面写耳机名的一部分，留空 = 默认播放设备；需要 PyAudioWPatch，install.bat 会装）。
注意它会录到耳机里的所有声音（音乐、其他软件），AI 说话时自动暂停收听。

| 变量 | 默认值 | 说明 |
|---|---|---|
| `VRC_AI_VOICE` | `0` | `1` = 开启语音（同 `--voice`） |
| `VRC_LISTEN_DEVICE` | 系统默认 | AI 从哪里听，例如 `CABLE-B Output` |
| `VRC_SPEAK_DEVICE` | 系统默认 | AI 往哪里说，例如 `CABLE Input` |
| `VRC_TTS` | `edge` | `edge`（在线，中文音色好）/ `pyttsx3`（离线，Windows 自带语音）/ `espeak` |
| `VRC_TTS_VOICE` | `zh-CN-XiaoxiaoNeural` | Edge 音色，如 `zh-CN-YunxiNeural`（男）、`zh-CN-XiaoyiNeural` |
| `VRC_STT_MODEL` | `small` | Whisper 模型：`base` 更快，`medium` 更准；有 NVIDIA 显卡会自动用 GPU |
| `VRC_STT_LANG` | `auto` | `auto` = 每句自动识别中/英/日/韩，AI 用对方的语言回复（语音也换成对应语言的音色）；写 `zh` 等则固定 |
| `EDGE_TTS_CAFILE` | 空 | 公司/学校网络有 HTTPS 代理时，指定证书文件 |

说明：
- AI 说话时会暂停收听（半双工），不会把自己的声音当成别人在说话。
- 语音本身不带名字，AI 会把说话人猜成 6 米内最近的玩家（需要开 `--vision`），否则记为"附近的人"。
- 已过滤 Whisper 在静音/音乐时常见的幻觉文本（如"字幕由…提供"、"谢谢观看"）。

## 拟人模式（默认开启）

角色用一个普通玩家的人设、口语化地语音聊天，不主动说自己是 AI；**请口头告诉在场的人这是 AI**。
被认真问两次"你是不是 AI"会承认（给没听到说明的人兜底）。方案和评估方法见 [docs/HUMAN_EVAL_PLAN.md](docs/HUMAN_EVAL_PLAN.md)。

- **对方说什么语言就用什么语言回**：每句话自动识别语言（中/英/日/韩），回复和 TTS 音色跟着换，对方换语言 AI 也跟着换。`VRC_TTS_VOICE_EN` / `_JA` / `_KO` 可指定各语言音色。
- 关闭：`start.bat --no-human`，或 `.env` 里写 `VRC_AI_HUMAN=0`（回到"我是 AI"人设和开场白）。
- 拟人模式下有语音时不发聊天框；回复边生成边说；回复慢时偶尔先说"嗯…"；对方停顿后接着说会合并成一句再回答；
  用耳机回环收音时（`loopback:`）AI 说话时也在听，被插话会停下来。
- 角色设定在 `personas/default.toml`；聊天中随口编的细节（"我养了只猫"）会记下来保持前后一致：
  长期的存在 `personas/default.facts.json`（下次启动还记得，删掉就重来），"今天刚到这个房间"这类只记到本次结束。
  每轮回复长短会随机（偶尔只回一句）。
- 离线评估：`python -m vrc_ai.eval_offline` 用 50 条台词（含追问年龄、问是不是 AI、让写代码、骂人、英日语…）
  跑一遍真实 DeepSeek 并让 DeepSeek 当裁判打分，报告写到 `docs/persona_eval_report.md`（约 90 次调用，约 0.01 美元）。
- 每轮对话的识别文本、回复和各环节耗时写在 `eval_logs/<日期>/<时间>.jsonl`（不含音频和密钥），退出时打印延迟汇总。

| 变量 | 默认值 | 说明 |
|---|---|---|
| `VRC_AI_HUMAN` | `1` | `0` = 关闭拟人模式 |
| `VRC_AI_PERSONA_FILE` | `personas/default.toml` | 角色设定（年龄、在哪、作息、爱好、口头禅、不懂的领域…），用记事本改 |
| `VRC_AI_HUMAN_PERSONA` | 空 | 直接写一整段人设提示词（会覆盖设定文件） |
| `VRC_FILLER_PROB` / `VRC_FILLER_DELAY` | `0.35` / `0.7` | 回复没出来时说"嗯…"的概率 / 等待秒数 |
| `VRC_VAD_HANGOVER` | `0.4` | 对方停顿多久算说完（秒） |
| `VRC_EVAL_LOG_DIR` | `eval_logs` | 对话日志目录，留空 = 不记录 |

有 NVIDIA 显卡时，install.bat 会装 CUDA 库让语音识别用显卡（约 0.2 秒/句，CPU 约 3 秒）。

## VR 全身模式（AnyaDance）

使用 [AnyaDance](https://github.com/anyapipira/AnyaDance)（Apache-2.0，Pipira 的 Project Anya 的一部分）提供的
SteamVR 虚拟设备驱动，让 AI 以 VR 玩家身份进入 VRChat。本项目只实现了它的 UDP 协议客户端（`vrc_ai/vr_body.py`），没有复制其代码。

1. 从 [AnyaDance Releases](https://github.com/anyapipira/AnyaDance/releases) 下载并解压，运行 `AnyaDance.exe` →
   同意说明 → **Register Driver** → **Restart SteamVR**。
2. **关闭 `AnyaDance.exe`**（它会持续发送 T 姿势，和本程序抢控制权），驱动会继续运行。
3. 以 VR 模式启动 VRChat（建议开启全身追踪校准），然后运行 `python -m vrc_ai.main --vr-body`。
4. 视觉：虚拟头显的画面会显示在桌面窗口里，`--vision` 截取的就是 AI 的视角。

控制映射：左摇杆 = 移动，整个身体旋转 = 转向（不受 VRChat 跳转式转向设置影响），右手 A 键 = 跳跃，
头部会自动看向前方 8 米内最近的玩家；DeepSeek 可以在决策中附带动作（wave/nod/shake/point/clap/thumbs_up/dance）。
姿势参数是通用初始值，不同 Avatar 比例需在游戏内微调（`vr_body.py` 顶部的 `POSE_IDLE` 等常量）。

用完请在 AnyaDance 中 **Unregister Driver** 并重启 SteamVR，恢复真实设备。
注意 AnyaDance 的免责声明：向在线游戏输入虚拟追踪数据可能违反服务条款，请在私人实例中使用并标明 AI 身份。

| 变量 | 默认值 | 说明 |
|---|---|---|
| `VRC_AI_VR_BODY` | `0` | `1` = 开启 VR 全身（同 `--vr-body`） |
| `ANYADANCE_PORT` | `39570` | AnyaDance 驱动的 UDP 端口 |

## 线上测试（真实 DeepSeek）

```bash
python scripts/live_test.py
```

测试战略决策、对话、截图理解、完整运行，并统计延迟和费用，报告写到 `docs/live_test_report.md`。
一次完整测试约 26 次调用，费用约 0.01 美元。最近一次结果见 [docs/live_test_report.md](docs/live_test_report.md)。

关于模型：DeepSeek 现在的模型是 `deepseek-flash`（V4.1，支持看图）和 `deepseek-v4-pro`；
`deepseek-chat` 仍可用，等于关闭思考的 flash，延迟约 0.9 秒，适合实时决策（默认值）。

## 视觉校准

在开着 VRChat 的电脑上运行：

```bash
python -m vrc_ai.vision.calibrate
```

会打印识别到的每个名牌（方向、距离），并输出 `calibrate_out.png`（绿框 = 当作玩家，红框 = 忽略）。

1. 和朋友站在相距 1 米处运行一次，把打印出的名牌高度 `h` 填进 `VRC_NAMEPLATE_PX_1M`。
2. 让朋友站在屏幕最左/最右边缘，看方向是否接近 ±HFOV/2，不准就调整 `VRC_HFOV`。
3. 发送 `LookHorizontal=1` 一秒，看转了多少度，填进 `VRC_TURN_RATE`。

鬼抓人世界的提示文字（如 "You are IT"、"XXX 是鬼"）会被自动识别，规则在 `vrc_ai/games/tag_game.py` 里，
不同世界的文字不一样，可按需添加。

## 添加新游戏

在 `vrc_ai/games/` 新建插件，继承 `GamePlugin`，实现 `detect / fallback_intent / tick`（可选 `summarize`），
然后加入 `games/__init__.py` 的 `PLUGINS` 列表（放在 `IdleWander` 前面）。参考 `tag_game.py`。

## 注意

- 不开 `--vision` 时，真实环境中 AI 看不到玩家，只会漫步和聊天。
- 视觉依赖名牌可见：名牌被遮挡、关闭名牌显示、或者玩家在背后时识别不到。
- 防卡死依赖 Avatar 回传 `VelocityX/VelocityZ`；收不到时自动关闭该功能。
- Kill switch：在 Avatar 上添加 bool 参数 `AI_Enabled`，关掉即停止所有输入。
- 请在简介/聊天框中注明这是 AI 控制的角色，并遵守 VRChat 服务条款。
