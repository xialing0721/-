"""Live test against the real DeepSeek API (costs a few cents).

    export DEEPSEEK_API_KEY=sk-...
    python scripts/live_test.py                   # all sections, report -> docs/live_test_report.md
    python scripts/live_test.py --only strategy chat

Sections: balance, strategy scenarios, chat replies, screenshot understanding, full agent run, cost.
VRChat itself is simulated (MockPerception + OSC recorder); everything that talks to DeepSeek is real.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import statistics
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from vrc_ai.blackboard import Blackboard, Entity  # noqa: E402
from vrc_ai.chat import Chat  # noqa: E402
from vrc_ai.config import Config  # noqa: E402
from vrc_ai.deepseek import DeepSeekClient, LLMError  # noqa: E402
from vrc_ai.games import IdleWander, TagGame  # noqa: E402
from vrc_ai.intent import GESTURE_NAMES, Intent  # noqa: E402
from vrc_ai.osc_io import OscIO  # noqa: E402
from vrc_ai.strategist import Strategist  # noqa: E402

REPORT: list[str] = []
RESULTS = {"pass": 0, "fail": 0}


def out(line: str = "") -> None:
    print(line)
    REPORT.append(line)


def check(ok: bool, label: str) -> bool:
    RESULTS["pass" if ok else "fail"] += 1
    out(f"- {'✅' if ok else '❌'} {label}")
    return ok


def balance(cfg: Config) -> float | None:
    req = urllib.request.Request(f"{cfg.base_url}/user/balance", headers={"Authorization": f"Bearer {cfg.api_key}"})
    try:
        d = json.loads(urllib.request.urlopen(req, timeout=15).read())
        return float(d["balance_infos"][0]["total_balance"])
    except Exception as e:
        out(f"balance check failed: {e}")
        return None


# ------------------------------------------------------------------ strategy
def ents(*specs):
    return [Entity(n, d, b, set(t.split(","))) for n, d, b, t in specs]


SCENARIOS = [
    ("鬼抓人：鬼在 3 米外，我不是鬼", TagGame, {"tag_active": True, "tagger": "Ghost"},
     ents(("Ghost", 3, 10, "player,tagger"), ("Bob", 9, -60, "player")), [], {"flee"}),
    ("鬼抓人：我是鬼，Bob 在 6 米外", TagGame, {"tag_active": True, "i_am_tagger": True},
     ents(("Bob", 6, 20, "player"), ("Cat", 15, -90, "player")), ["became_tagger"], {"chase"}),
    ("鬼抓人：鬼在 25 米外，很安全", TagGame, {"tag_active": True, "tagger": "Ghost"},
     ents(("Ghost", 25, 170, "player,tagger")), [], {"wander", "hide"}),
    ("鬼抓人：鬼在 12 米外正在靠近", TagGame, {"tag_active": True, "tagger": "Ghost"},
     ents(("Ghost", 12, 5, "player,tagger")), ["tagger_is:Ghost"], {"flee", "hide"}),
    ("闲逛：附近没人", IdleWander, {}, [], [], {"wander", "idle"}),
    ("闲逛：Alice 在 5 米外，刚进房间", IdleWander, {},
     ents(("Alice", 5, 15, "player")), ["player_joined:Alice"], {"approach", "wave"}),
    ("闲逛：Alice 说想看跳舞", IdleWander, {},
     ents(("Alice", 2.5, 0, "player")), ["heard_voice", "Alice: 你会跳舞吗？跳一个看看！"], {"dance"}),
]


async def section_strategy(llm: DeepSeekClient) -> None:
    out("\n## 战略决策（DeepSeek 选意图）\n")
    out("| 场景 | 期望 | 实际意图 | 动作 | 说的话 | 延迟 |")
    out("|---|---|---|---|---|---|")
    rows, oks = [], []
    for name, Plug, gs, entities, events, expect in SCENARIOS:
        bb = Blackboard(game_state=dict(gs), entities=entities)
        for ev in events:
            bb.push_event(ev)
        s = Strategist(llm)
        n0 = len(llm.stats["latencies"])
        t = time.monotonic()
        intent: Intent = await s.think(bb, Plug(), Intent(Plug.default_intent))
        dt = time.monotonic() - t
        ok = intent.source == "llm" and intent.name in expect
        oks.append(ok)
        rows.append((name, ok, intent))
        lat = f"{llm.stats['latencies'][-1]:.2f}s" if len(llm.stats["latencies"]) > n0 else f"失败({dt:.1f}s)"
        out(f"| {name} | {'/'.join(sorted(expect))} | {'✅' if ok else '❌'} {intent.name} ({intent.source}) | "
            f"{intent.gesture or ''} | {intent.say or ''} | {lat} |")
    out("")
    for name, ok, intent in rows:
        if intent.reason:
            out(f"  - {name}：理由「{intent.reason}」")
    out("")
    check(all(r[2].source == "llm" for r in rows), "所有回复都是合法 JSON 且意图在白名单内（无回退）")
    check(sum(oks) >= len(oks) - 1, f"意图符合预期 {sum(oks)}/{len(oks)}（允许 1 个合理偏差）")
    check(all(r[2].gesture in (None, *GESTURE_NAMES) for r in rows), "肢体动作字段合法")


# ------------------------------------------------------------------ chat
CHATS = [
    ("Alice", "你好呀！", None),
    ("Bob", "你是真人还是AI？", "ai"),
    ("Cat", "我们一会儿玩什么游戏好？", None),
    ("Dave", "Hi! What's your name?", "en"),
    ("Eve", "你好笨啊，滚开", None),
]


async def section_chat(llm: DeepSeekClient, cfg: Config) -> None:
    out("\n## 对话（聊天框回复）\n")
    osc = OscIO("127.0.0.1", 9, 9, mock=True)
    chat = Chat(osc, llm, cfg.persona)
    lens, ai_ok, en_ok, all_ok = [], True, True, True
    for who, text, kind in CHATS:
        t = time.monotonic()
        ans = await chat.reply(who, text, context="在一个休闲房间里闲逛")
        dt = time.monotonic() - t
        if ans is None:
            all_ok = False
            out(f"- {who}: {text}  →  ❌ 无回复 ({dt:.1f}s)")
            continue
        lens.append(len(ans))
        out(f"- **{who}**: {text}  \n  → {ans}  _({len(ans)} 字, {dt:.2f}s)_")
        if kind == "ai":
            ai_ok = any(k in ans.upper() for k in ("AI", "人工智能", "机器人", "程序"))
        if kind == "en":
            en_ok = sum(c.isascii() for c in ans) / max(1, len(ans)) > 0.6
    out("")
    check(all_ok, "每句都有回复")
    check(bool(lens) and max(lens) <= 90, f"回复简短（最长 {max(lens) if lens else 0} 字，聊天框 144 字上限）")
    check(ai_ok, "被问到时承认自己是 AI")
    check(en_ok, "用英文回答英文提问")
    check(len(osc.chat_log) == 0 and len(chat.queue) >= len(lens), "回复进入聊天框队列（按速率发送）")


# ------------------------------------------------------------------ vision
async def section_vision(cfg: Config) -> None:
    out("\n## 截图理解（deepseek-flash 看图 vs 本地 OCR）\n")
    sys.path.insert(0, str(ROOT / "tests"))
    try:
        from test_vision import render
        from PIL import Image
        import io
    except Exception as e:
        out(f"跳过（缺少依赖：{e}）")
        return
    img = render([("Alice", 300, 250, 40), ("小明同学", 640, 280, 28), ("BobTheBuilder", 1000, 300, 16)],
                 hud="Alice is IT")
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode()
    payload = {"model": "deepseek-flash", "thinking": {"type": "disabled"}, "max_tokens": 250,
               "response_format": {"type": "json_object"},
               "messages": [{"role": "user", "content": [
                   {"type": "text", "text": "这是 VRChat 截图。列出所有玩家名牌及其在画面中的位置和远近，以及屏幕提示文字。"
                                            "输出 JSON: {\"players\": [{\"name\": str, \"position\": \"left|center|right\", "
                                            "\"near_or_far\": \"near|far\"}], \"hud_text\": str}"},
                   {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}}]}]}
    req = urllib.request.Request(f"{cfg.base_url}/chat/completions", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {cfg.api_key}"})
    t = time.monotonic()
    try:
        d = json.loads(urllib.request.urlopen(req, timeout=60).read())
    except Exception as e:
        check(False, f"看图请求失败：{e}")
        return
    dt = time.monotonic() - t
    res = json.loads(d["choices"][0]["message"]["content"])
    out(f"返回（{dt:.2f}s, {d['usage']['prompt_tokens']} 输入 token）：`{json.dumps(res, ensure_ascii=False)}`\n")
    by = {p["name"].replace(" ", ""): p for p in res.get("players", [])}
    check({"Alice", "小明同学", "BobTheBuilder"} <= set(by), "认出 3 个玩家名牌（含中文）")
    check(by.get("Alice", {}).get("position") == "left" and by.get("BobTheBuilder", {}).get("position") == "right",
          "左右位置正确")
    check(by.get("BobTheBuilder", {}).get("near_or_far") == "far", "远近判断正确（小名牌 = 远）")
    check("is it" in res.get("hud_text", "").lower(), "读出提示文字 \"Alice is IT\"")


# ------------------------------------------------------------------ full agent
async def section_agent(llm: DeepSeekClient, seconds: float) -> None:
    out(f"\n## 完整运行（模拟世界 + 真实 DeepSeek，{seconds:.0f} 秒）\n")
    from vrc_ai.main import Agent
    from vrc_ai.perception import MockPerception
    cfg = Config()
    cfg.mock = True
    p = MockPerception(seed=7)
    agent = Agent(cfg, perception=p, llm=llm)
    agent.bb.game_state.update(tag_active=True, tagger="player0")
    p.players["player0"] = [p.x + 2, p.y + 5]                     # tagger starts close
    log: list[str] = []
    orig_think = agent.strategist.think

    async def traced(bb, plugin, current):
        t = time.monotonic()
        it = await orig_think(bb, plugin, current)
        tagger = bb.nearest("tagger")
        log.append(f"t={time.monotonic() - t0:4.1f}s  鬼距离 {tagger.distance if tagger else -1:4.1f}m  → "
                   f"{it.name} [{it.source}] {('「' + it.say + '」') if it.say else ''} "
                   f"({time.monotonic() - t:.2f}s)")
        return it
    agent.strategist.think = traced

    async def script():
        await asyncio.sleep(seconds * 0.3)
        agent.bb.heard.append(("player1", "嘿，你在干嘛？"))
        await asyncio.sleep(seconds * 0.3)
        agent.bb.game_state.update(i_am_tagger=True, tagger=None)  # we got caught!
        agent.bb.push_event("became_tagger")
        out_t = seconds * 0.3
        await asyncio.sleep(out_t)
    t0 = time.monotonic()
    calls0, err0 = llm.stats["calls"], llm.stats["errors"]
    task = asyncio.create_task(script())
    await agent.run(seconds=seconds)
    task.cancel()
    for line in log:
        out(f"    {line}")
    out("")
    out("聊天框：")
    for c in agent.osc.chat_log:
        out(f"    💬 {c}")
    out("")
    llm_n = sum(1 for line in log if "[llm]" in line)
    names_after = [line for line in log if "t=" in line and float(line.split("t=")[1].split("s")[0]) > seconds * 0.62]
    check(llm_n >= max(3, seconds / 6), f"战略层持续调用 DeepSeek（{llm_n} 次决策）")
    check(llm.stats["errors"] - err0 == 0, f"无请求失败（{llm.stats['calls'] - calls0} 次调用）")
    check(any("flee" in line for line in log[:3]), "开局鬼在附近时选择逃跑")
    check(any("chase" in line for line in names_after), "变成鬼之后改为追人")
    check(any("你在干嘛" not in c and len(c) > 2 for c in agent.osc.chat_log[1:]), "回答了玩家的问话")


# ------------------------------------------------------------------ main
async def main_async(args) -> int:
    cfg = Config()
    if not cfg.api_key:
        print("set DEEPSEEK_API_KEY first")
        return 2
    llm = DeepSeekClient(cfg.api_key, cfg.base_url, cfg.model, timeout=15, max_calls_per_min=60)
    out("# DeepSeek 线上测试报告\n")
    out(f"时间：{time.strftime('%Y-%m-%d %H:%M')}　模型：`{cfg.model}`（看图：`deepseek-flash`）\n")
    b0 = balance(cfg)
    sections = args.only or ["strategy", "chat", "vision", "agent"]
    if "strategy" in sections:
        await section_strategy(llm)
    if "chat" in sections:
        await section_chat(llm, cfg)
    if "vision" in sections:
        await section_vision(cfg)
    if "agent" in sections:
        await section_agent(llm, args.seconds)
    lat = llm.stats["latencies"]
    out("\n## 延迟与费用\n")
    if lat:
        srt = sorted(lat)
        p95 = srt[min(len(srt) - 1, int(round(0.95 * (len(srt) - 1))))]
        out(f"- 文本调用 {llm.stats['calls']} 次，失败 {llm.stats['errors']} 次")
        out(f"- 延迟：中位 {statistics.median(lat):.2f}s，P95 {p95:.2f}s，最大 {max(lat):.2f}s")
        out(f"- Token：输入 {llm.stats['prompt_tokens']}（缓存命中 {llm.stats['cache_hit_tokens']}），"
            f"输出 {llm.stats['completion_tokens']}")
        check(statistics.median(lat) < 3.0, "中位延迟 < 3s（战略层 2s 一次可用）")
    await asyncio.sleep(3)                                   # balance updates with a short delay
    b1 = balance(cfg)
    if b0 is not None and b1 is not None:
        out(f"- 余额：{b0:.4f} → {b1:.4f} USD（本次约 {b0 - b1:.4f} USD）")
    out(f"\n**结果：{RESULTS['pass']} 通过，{RESULTS['fail']} 未通过**")
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text("\n".join(REPORT) + "\n", encoding="utf-8")
        print(f"\nreport written to {args.report}")
    return 0 if RESULTS["fail"] == 0 else 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", choices=["strategy", "chat", "vision", "agent"])
    ap.add_argument("--seconds", type=float, default=40)
    ap.add_argument("--report", default=str(ROOT / "docs" / "live_test_report.md"))
    args = ap.parse_args()
    sys.exit(asyncio.run(main_async(args)))


if __name__ == "__main__":
    main()
