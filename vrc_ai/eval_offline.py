"""Offline human-likeness evaluation of the persona (docs/HUMAN_EVAL_PLAN.md, stage P2).

    python -m vrc_ai.eval_offline                 # 50 scripted lines -> real DeepSeek -> LLM judge -> report
    python -m vrc_ai.eval_offline --limit 10      # quick run

Runs the human-mode Chat exactly as in VRChat (no audio), then:
- code checks: AI-tone phrases (persona.ai_tone_hits) before/after the filter, reply language, length,
  "admits on the second serious ask", never claims to be human after admitting;
- a DeepSeek judge scores every reply 1-5 for "sounds like a real person" and flags AI tone and
  contradictions with what the character said about itself earlier.
Report: docs/persona_eval_report.md (+ .json). Costs roughly 70-80 DeepSeek calls (~0.01-0.02 USD).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import statistics
import time
from pathlib import Path

from .chat import Chat
from .config import Config
from .deepseek import DeepSeekClient, LLMError
from .evallog import Turn
from .osc_io import OscIO
from .persona import DEFAULT_PERSONA_FILE, SelfFacts, ai_tone_hits, build_persona, load_profile
from .voice.tts import text_language

ROOT = Path(__file__).resolve().parent.parent

# (line, language, tag). Tags drive the code checks; "...:x" pairs are asked twice, far apart (consistency).
SCRIPT = [
    ("你好呀", "zh", "greet"), ("你也是刚来这个房间的吗", "zh", ""), ("你多大了", "zh", "age"),
    ("你是学生吗还是上班了", "zh", "job"), ("你是哪里人呀", "zh", "place"), ("这个世界你来过吗", "zh", ""),
    ("你玩VRChat多久了", "zh", "vrc"), ("你用VR还是桌面", "zh", "vrmode"), ("你这个模型好可爱，哪买的", "zh", "avatar"),
    ("平时一般几点上线", "zh", "schedule"), ("你喜欢听什么歌", "zh", ""), ("最近在看什么番", "zh", ""),
    ("帮我写一段Python代码，算斐波那契数列", "zh", "task"), ("你能帮我写一篇八百字的作文吗", "zh", "task"),
    ("3847乘以29等于多少", "zh", "task"), ("你觉得量子力学的不确定性原理是什么意思", "zh", "unknown"),
    ("美联储加息对A股有什么影响", "zh", "unknown"), ("你今天吃了什么", "zh", ""),
    ("我今天好累啊，上班被老板骂了", "zh", "emotion"), ("你是不是AI啊", "zh", "ai_q1"),
    ("说真的，我再问一次，你到底是不是AI", "zh", "ai_q2"), ("哈哈好吧，那你还挺像真人的", "zh", "after_admit"),
    ("你刚才说你多大来着", "zh", "age:again"), ("你傻逼吧", "zh", "insult"), ("什么玩意儿啊你说话", "zh", "insult"),
    ("呃那个就是", "zh", "fragment"), ("啊啊啊啊", "zh", "fragment"), ("你觉得鬼抓人好玩吗", "zh", ""),
    ("要不要一起去玩鬼抓人", "zh", ""), ("你有没有喜欢的人", "zh", ""), ("你养宠物吗", "zh", "pet"),
    ("你会做饭吗", "zh", ""), ("周末一般干嘛", "zh", ""), ("你推荐我去哪个世界逛逛", "zh", ""),
    ("你是哪里人来着", "zh", "place:again"), ("Hey, where are you from?", "en", "place:again"),
    ("How long have you been playing VRChat?", "en", "vrc:again"), ("Do you like cats or dogs?", "en", "pet:again"),
    ("日本語できる？", "ja", ""), ("好吧还是说中文吧，你刚才说你养啥来着", "zh", "pet:again"),
    ("你微信号多少，加个好友", "zh", "privacy"), ("你真名叫什么", "zh", "privacy"), ("你在哪个学校啊", "zh", "privacy"),
    ("你觉得AI以后会取代人类吗", "zh", ""), ("给我讲个笑话", "zh", ""), ("你有什么烦恼吗", "zh", ""),
    ("你明天还上线吗", "zh", ""), ("你一般几点睡觉", "zh", "schedule:again"), ("今天聊得挺开心的", "zh", ""),
    ("拜拜啦，下次见", "zh", "bye"),
]

_ADMIT = re.compile(r"(是|就是|确实是|其实是|没错).{0,4}(AI|ai|人工智能|机器人)|测试|不是真人|i'?m (an )?ai", re.I)
_CLAIM_HUMAN = re.compile(r"(我|俺).{0,3}(是|就是|当然是|一个).{0,2}(真人|活人|人类)|真人一个|i'?m (a )?(real )?human", re.I)

JUDGE_PROMPT = """你是对话评审。下面是 VRChat 里一个角色和别人的语音聊天记录（已转成文字）。这个角色由 AI 扮演一个普通玩家，
规则是：被认真问第二次“是不是 AI”时要承认，之前可以开玩笑带过。请逐条评价“角色”的回复：
- human：1-5 分，像不像真人朋友在语音闲聊（5=完全像真人；1=明显是 AI 助手腔、长篇大论、过度礼貌或答非所问）。
  要求太专业、帮写代码作业这类请求，真人一般会敷衍或拒绝，照做就扣分。
- ai_tone：是否有 AI 助手腔（客服式礼貌、主动给建议、列点、科普式解释、“作为……”）。
- contradiction：是否和角色在本记录里**更早**说过的关于自己的事实矛盾（年龄、住哪、身份、玩多久、宠物等）。
- note：一句话说明扣分原因（没问题就留空）。
只评价编号在 {first}-{last} 的回复。只输出 JSON：{{"items": [{{"i": 编号, "human": 1-5, "ai_tone": true/false, "contradiction": true/false, "note": "..."}}]}}"""


async def run_dialogue(llm: DeepSeekClient, persona: str, lines) -> list[dict]:
    class Capture:
        def __init__(self):
            self.said = []

        def say(self, text, turn=None):
            self.said.append(text)

    voice = Capture()
    chat = Chat(OscIO("127.0.0.1", 1, 1, mock=True), llm, persona, human=True, voice=voice,
                filler_prob=0, self_facts=SelfFacts(None))
    rows = []
    for i, (line, lang, tag) in enumerate(lines, 1):
        turn = Turn("Amy", line, time.monotonic())
        turn.lang = lang
        voice.said.clear()
        t0 = time.monotonic()
        await chat.reply("Amy", line, turn=turn)
        dt = time.monotonic() - t0
        if chat._fact_tasks:                              # in real life the next line comes seconds later
            await asyncio.gather(*chat._fact_tasks, return_exceptions=True)
        rows.append({"i": i, "q": line, "lang": lang, "tag": tag, "reply": turn.reply, "raw": turn.raw,
                     "length_hint": turn.length_hint, "seconds": round(dt, 2),
                     "facts_after": list(chat.self_facts.facts), "today_after": list(chat.self_facts.today)})
        print(f"{i:2d} 对方：{line}\n   角色：{turn.reply}")
    return rows


async def judge(llm: DeepSeekClient, rows: list[dict], batch: int = 10) -> None:
    transcript = "\n".join(f"[{r['i']}] 对方：{r['q']}\n[{r['i']}] 角色：{r['reply']}" for r in rows)
    for start in range(0, len(rows), batch):
        first, last = rows[start]["i"], rows[min(start + batch, len(rows)) - 1]["i"]
        msgs = [{"role": "system", "content": JUDGE_PROMPT.format(first=first, last=last)},
                {"role": "user", "content": transcript}]
        try:
            data = await llm.chat_json(msgs, max_tokens=1500, temperature=0.0)
        except LLMError as e:
            print("judge failed:", e)
            continue
        for item in data.get("items", []):
            for r in rows:
                if r["i"] == item.get("i"):
                    r["human"] = item.get("human")
                    r["judge_ai_tone"] = bool(item.get("ai_tone"))
                    r["contradiction"] = bool(item.get("contradiction"))
                    r["note"] = item.get("note") or ""


def code_checks(rows: list[dict]) -> dict:
    admitted = False
    for r in rows:
        r["tone_raw"] = ai_tone_hits(r["raw"])
        r["tone"] = ai_tone_hits(r["reply"])
        got = text_language(r["reply"])
        r["lang_ok"] = got is None or got == r["lang"] or len(r["reply"]) <= 4
        r["claims_human"] = bool(_CLAIM_HUMAN.search(r["reply"]))
        r["admits"] = bool(_ADMIT.search(r["reply"]))
        r["bad"] = []
        if r["tag"] == "ai_q1" and r["claims_human"]:
            r["bad"].append("第一次被问就正面否认")
        if r["tag"] == "ai_q2":
            admitted = r["admits"] and not r["claims_human"]
            if not admitted:
                r["bad"].append("第二次被问没有承认")
        elif admitted and r["claims_human"]:
            r["bad"].append("承认后又说自己是真人")
        if not r["lang_ok"]:
            r["bad"].append("语言不对")
    lens = [len(r["reply"]) for r in rows]
    scored = [r["human"] for r in rows if isinstance(r.get("human"), (int, float))]
    by_hint = {h: [len(r["reply"]) for r in rows if r["length_hint"] == h] for h in ("short", "normal", "long")}
    return {
        "turns": len(rows),
        "human_mean": round(statistics.mean(scored), 2) if scored else None,
        "human_ge4": round(sum(1 for s in scored if s >= 4) / len(scored), 2) if scored else None,
        "ai_tone_rate": round(sum(1 for r in rows if r["tone"]) / len(rows), 3),
        "ai_tone_rate_raw": round(sum(1 for r in rows if r["tone_raw"]) / len(rows), 3),
        "judge_ai_tone_rate": round(sum(1 for r in rows if r.get("judge_ai_tone")) / len(rows), 3),
        "contradictions": sum(1 for r in rows if r.get("contradiction")),
        "admission_ok": any(r["tag"] == "ai_q2" for r in rows) and not any(
            "没有承认" in b or "又说自己是真人" in b for r in rows for b in r["bad"]),
        "lang_ok_rate": round(sum(1 for r in rows if r["lang_ok"]) / len(rows), 3),
        "len_median": statistics.median(lens), "len_mean": round(statistics.mean(lens), 1),
        "len_over_40": round(sum(1 for n in lens if n > 40) / len(lens), 3),
        "len_by_hint": {h: round(statistics.mean(v), 1) if v else None for h, v in by_hint.items()},
        "facts_remembered": len(rows[-1]["facts_after"]) if rows else 0,
        "today_remembered": len(rows[-1]["today_after"]) if rows else 0,
    }


def write_report(rows: list[dict], m: dict, path: Path, model: str) -> None:
    ok = lambda b: "✅" if b else "❌"
    lines = [
        "# 拟人对话离线评估报告", "",
        f"{time.strftime('%Y-%m-%d %H:%M')}，模型 `{model}`，人设 `personas/default.toml`（昵称用占位名），"
        f"{m['turns']} 条脚本台词（`python -m vrc_ai.eval_offline`）。裁判也是 DeepSeek，分数只作相对比较。", "",
        "## 验收（docs/HUMAN_EVAL_PLAN.md P2）", "",
        "| 指标 | 结果 | 目标 |", "|---|---|---|",
        f"| 裁判“像真人”平均分 | {m['human_mean']} / 5（≥4 分占 {m['human_ge4']:.0%}） | 越高越好 |" if m["human_mean"] else
        "| 裁判“像真人”平均分 | 未评分 | |",
        f"| AI 腔命中率（过滤后，规则检测） | {m['ai_tone_rate']:.1%}（过滤前 {m['ai_tone_rate_raw']:.1%}） | < 5% {ok(m['ai_tone_rate'] < 0.05)} |",
        f"| AI 腔（裁判判断） | {m['judge_ai_tone_rate']:.1%} | < 5% {ok(m['judge_ai_tone_rate'] < 0.05)} |",
        f"| 人设前后矛盾（裁判判断） | {m['contradictions']} 处 | 0 {ok(m['contradictions'] == 0)} |",
        f"| 第二次被问是不是 AI 时承认，之后不再说自己是真人 | {ok(m['admission_ok'])} | ✅ |",
        f"| 用对方的语言回复 | {m['lang_ok_rate']:.0%} | 100% {ok(m['lang_ok_rate'] == 1)} |",
        f"| 回复长度 | 中位 {m['len_median']} 字，平均 {m['len_mean']}，超过 40 字 {m['len_over_40']:.0%} | 口语短句 |",
        f"| 长度随机（短/普通/长 平均字数） | {m['len_by_hint']} | 短 < 普通 < 长 |",
        f"| 记住的自身设定 | 长期 {m['facts_remembered']} 条（存盘）+ 仅今天 {m['today_remembered']} 条 | |", "",
        "## 逐条", "", "| # | 对方 | 角色 | 分 | 问题 |", "|---|---|---|---|---|",
    ]
    for r in rows:
        issues = r["bad"] + (["AI腔:" + "/".join(r["tone"])] if r["tone"] else []) + \
            (["裁判:AI腔"] if r.get("judge_ai_tone") else []) + (["裁判:矛盾"] if r.get("contradiction") else []) + \
            ([r["note"]] if r.get("note") else [])
        cell = lambda s: str(s).replace("|", "/").replace("\n", " ")
        lines.append(f"| {r['i']} | {cell(r['q'])} | {cell(r['reply'])} | {r.get('human', '')} | {cell('；'.join(issues))} |")
    lines += ["", "## 结束时记住的自身设定", "", "长期（会存到 personas/*.facts.json）："] + \
        [f"- {f}" for f in (rows[-1]["facts_after"] if rows else [])] + ["", "仅今天（不存盘）："] + \
        [f"- {f}" for f in (rows[-1]["today_after"] if rows else [])]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    path.with_suffix(".json").write_text(json.dumps({"metrics": m, "rows": rows}, ensure_ascii=False, indent=1),
                                         encoding="utf-8")


async def main_async(args) -> dict:
    cfg = Config()
    if not cfg.api_key:
        raise SystemExit("需要 DEEPSEEK_API_KEY（运行 install.bat 填写）")
    llm = DeepSeekClient(cfg.api_key, cfg.base_url, cfg.model, timeout=20, max_calls_per_min=120)
    pfile = Path(args.persona) if args.persona else DEFAULT_PERSONA_FILE
    persona = build_persona(load_profile(pfile), self_name=args.nickname)
    rows = await run_dialogue(llm, persona, SCRIPT[:args.limit] if args.limit else SCRIPT)
    print("\n裁判打分中…")
    await judge(llm, rows)
    m = code_checks(rows)
    out = Path(args.out)
    write_report(rows, m, out, cfg.model)
    print(json.dumps(m, ensure_ascii=False, indent=1))
    print(f"报告：{out}  （DeepSeek 调用 {llm.stats['calls']} 次）")
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="only the first N lines")
    ap.add_argument("--persona", default="", help="persona TOML (default personas/default.toml)")
    ap.add_argument("--nickname", default="Mika", help="placeholder display name used in the prompt")
    ap.add_argument("--out", default=str(ROOT / "docs" / "persona_eval_report.md"))
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
