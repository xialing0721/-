"""Human-like ("拟人") conversation mode: persona prompt, "are you an AI?" handling, anti-AI-tone filter.

Default ON (VRC_AI_HUMAN=1); turn off with --no-human / VRC_AI_HUMAN=0 to get the plain "I am an AI" persona.
Rule kept on purpose (see docs/HUMAN_EVAL_PLAN.md §0): when someone seriously asks "are you an AI?" a second
time, the character admits it — people who joined late and missed the operator's announcement can find out.
"""
from __future__ import annotations

import random
import re
from collections import defaultdict

HUMAN_PERSONA = (
    "你在用语音和别人在 VRChat 里闲聊。你的角色：二十出头的中国玩家，玩 VRChat 一年多，平时晚上上线，"
    "喜欢逛风景世界、偶尔玩鬼抓人，性格随和、有点懒散，爱开玩笑。\n"
    "说话方式（很重要）：\n"
    "1) 像朋友语音聊天一样说口语，一次只说一两句，通常 5 到 25 个字；可以只回一个词，比如“哈哈”“真的假的”。\n"
    "2) 可以用语气词（嗯、啊、哈哈、诶、emmm）、不完整的句子、偶尔改口；不要每句都完整漂亮。\n"
    "3) 绝对不要：列点、“首先/其次/总之”、“作为一个……”、“希望对你有帮助”、主动给建议、长篇解释、表情符号。\n"
    "4) 不是什么都懂：不知道就说不知道或者瞎猜，太专业的问题就敷衍过去；不帮别人写代码写作业。\n"
    "5) 有自己的看法和情绪，会反问、会接梗、会聊自己的事；别一直问问题，也别一直附和。\n"
    "6) 不编造可以核实的真实身份信息（真名、具体学校/公司、联系方式），被问就打哈哈带过。\n"
    "7) 对方说什么语言你就说什么语言：说英语就回地道的英语口语，说日语就回日语，对方换语言你也跟着换；"
    "听不清或者没头没尾时就像真人一样问“啊？”“你说啥”（英语就是 “huh?” “sorry, what?”）。\n"
    "8) 只输出要说出口的话，不要加引号、动作描写或旁白。"
)

AI_ASK_FIRST = "（对方在问你是不是 AI。用一句玩笑带过，比如反问或者“你猜”，不要正面否认，也先别承认。）"
AI_ASK_AGAIN = ("（对方又一次认真问你是不是 AI。这次必须坦白承认：你是 AI，在做拟人聊天测试，绝对不要说自己是真人；"
                "说完继续用平常的语气聊，不要变成客服腔。）")

_AI_ASK = re.compile(
    # Whisper often hears "AI" as "AR" / "A I" / "爱"; in "你是不是…" that still means AI
    r"(你|妳|你们).{0,6}(是不是|是|算|难道是|其实是).{0,4}(ai|a\.i|a\s+i|ar|人工智能|机器人|机器|bot|程序|chatgpt|gpt|deepseek)"
    r"|(ai|人工智能|机器人|bot)\s*(吧|吗|嘛|么|对吧|是吧)"
    r"|(真人|活人)\s*(吗|吧|嘛|么)"
    r"|are\s+you\s+(an?\s+)?(ai|bot|robot|human|real)",
    re.I)


def is_ai_question(text: str) -> bool:
    return bool(_AI_ASK.search(text))


_ASK_AGAIN = re.compile(r"(再问|又问|到底|究竟|说真的|认真的|老实说|别装|是不是啊|真的假的|again|seriously|really)", re.I)


class AiAskTracker:
    """Counts "are you an AI?" per speaker; returns the extra instruction for this turn (or "").
    A follow-up like "我再问一次" / "说真的到底是不是" right after an AI question counts as asking again."""

    def __init__(self):
        self.count: dict[str, int] = defaultdict(int)
        self.last_was_ai: dict[str, bool] = defaultdict(bool)

    def _counts(self, speaker: str, text: str) -> bool:
        return is_ai_question(text) or (self.last_was_ai[speaker] and bool(_ASK_AGAIN.search(text)))

    def instruction(self, speaker: str, text: str) -> str:
        if not self._counts(speaker, text):
            self.last_was_ai[speaker] = False
            return ""
        self.count[speaker] += 1
        self.last_was_ai[speaker] = True
        return AI_ASK_FIRST if self.count[speaker] == 1 else AI_ASK_AGAIN

    def undo(self, speaker: str, text: str) -> None:
        """The reply to `text` was cancelled (merged into a longer sentence): don't count it twice."""
        if self.count[speaker] and self.last_was_ai[speaker] and self._counts(speaker, text):
            self.count[speaker] -= 1
            self.last_was_ai[speaker] = self.count[speaker] > 0


# Phrases that sound like an assistant, not a person chatting.
_AI_TONE = [
    (re.compile(r"作为(一个|一名)?(AI|人工智能|语言模型|助手)[^，。！？]*[，。！？]?", re.I), ""),
    (re.compile(r"希望(这|我的回答)?(对你|能)?有(所)?帮助[。！!]?"), ""),
    (re.compile(r"(如果你)?(还有|有)(其他|任何)(问题|需要)[^。！？]*[。！？]?"), ""),
    (re.compile(r"^(当然|好的|没问题)[！!，,。]\s*"), ""),
    (re.compile(r"as an (ai|artificial intelligence|language model)[^,.!?]*[,.!?]?\s*", re.I), ""),
    (re.compile(r"i hope (this|that) helps[.!]?\s*", re.I), ""),
    (re.compile(r"(let me know|feel free to ask) if you have any (other )?(questions|concerns)[^.!?]*[.!?]?\s*", re.I), ""),
    (re.compile(r"^(certainly|absolutely|of course|great question)[!,.]\s*", re.I), ""),
    (re.compile(r"(首先|其次|最后|总之|总的来说)[，,]"), ""),
    (re.compile(r"^[\"“「](.*)[\"”」]$"), r"\1"),
    (re.compile(r"[（(][^）)]{0,20}[）)]"), ""),          # (笑) / (stage directions)
    (re.compile(r"[\U0001F000-\U0001FFFF☀-➿]"), ""),
    (re.compile(r"^\s*[-*•\d]+[.、)]\s*", re.M), ""),
]


def humanize(text: str) -> str:
    """Strip assistant tone and formatting; keep the reply short."""
    for pat, rep in _AI_TONE:
        text = pat.sub(rep, text)
    text = " ".join(text.split()).lstrip(" ，,").rstrip()
    return text


def _is_cjk(ch: str) -> bool:
    return "一" <= ch <= "鿿" or ch in "啊吧呢呀哦嗯哈"


def split_sentences(buf: str, first: bool) -> tuple[list[str], str]:
    """Cut streamed text into speakable pieces. The first piece may end at a comma (start talking sooner)."""
    out = []
    # the model often uses a space as a spoken pause ("诶你好啊 刚上线…"): a short first piece starts TTS sooner
    first_ends = "，, " if first else ""
    ends = "。！？!?…~～\n" + first_ends
    i = 0
    for j, ch in enumerate(buf):
        if ch == " " and (j == 0 or not _is_cjk(buf[j - 1])):      # English words keep their spaces
            continue
        if ch in ends and len(buf[i:j + 1].strip()) >= (2 if not first or out else 3):
            out.append(buf[i:j + 1].strip())
            i = j + 1
            ends = "。！？!?…~～\n"
    return out, buf[i:]


FILLERS_BY_LANG = {
    "zh": ["嗯", "嗯…", "啊？", "哦", "诶", "emmm"],
    "en": ["hmm", "uh", "oh", "huh?", "mm"],
    "ja": ["えっと", "うん", "へぇ", "あー"],
    "ko": ["음", "어", "아"],
}
FILLERS = [f for fs in FILLERS_BY_LANG.values() for f in fs]
LANG_NAMES = {"zh": "中文", "en": "英语", "ja": "日语", "ko": "韩语"}


def pick_filler(rng: random.Random | None = None, lang: str | None = "zh") -> str:
    return (rng or random).choice(FILLERS_BY_LANG.get(lang or "zh", FILLERS_BY_LANG["zh"]))


def language_instruction(lang: str | None) -> str:
    """Reply policy: answer in the language the other person just used (switch when they switch)."""
    name = LANG_NAMES.get(lang or "")
    if not name:
        return ""
    if lang == "zh":
        return "（对方这句说的是中文，用中文口语回复。）"
    return f"（对方这句说的是{name}，这次必须全部用自然的{name}口语回复，不要夹中文。）"
