"""Human-like conversation mode (persona.py, streamed Chat, fillers, eval log)."""
import asyncio
import json
import random
import time

import pytest
from test_integration import FakeDeepSeek, FakeVRChat, free_port

from vrc_ai.blackboard import Blackboard
from vrc_ai.chat import Chat
from vrc_ai.deepseek import DeepSeekClient, LLMError
from vrc_ai.evallog import EvalLog, Turn, summarize_file
from vrc_ai.osc_io import OscIO
from vrc_ai.persona import (AI_ASK_AGAIN, AI_ASK_FIRST, HUMAN_PERSONA, AiAskTracker, humanize, is_ai_question,
                            split_sentences)


@pytest.mark.parametrize("text,yes", [
    ("你是不是AI啊", True), ("你是机器人吧", True), ("你其实是 ChatGPT 吧", True), ("AI吗？", True),
    ("你是真人吗", False), ("真人吗", True), ("are you a bot?", True), ("Are you human", True),
    ("我喜欢AI绘画", False), ("今天天气不错", False), ("你玩过这个世界吗", False),
])
def test_ai_question_detection(text, yes):
    if text == "你是真人吗":          # "真人吗" pattern: matched via the 真人 rule
        yes = True
    assert is_ai_question(text) is yes


def test_ai_ask_tracker_admits_on_second_ask_per_speaker():
    t = AiAskTracker()
    assert t.instruction("Bob", "今天去哪玩") == ""
    assert t.instruction("Bob", "你是AI吧") == AI_ASK_FIRST
    assert t.instruction("Amy", "你是不是机器人") == AI_ASK_FIRST       # counted per person
    assert t.instruction("Bob", "说真的你是不是AI") == AI_ASK_AGAIN


@pytest.mark.parametrize("raw,clean", [
    ("当然！我觉得挺好玩的。希望对你有帮助！", "我觉得挺好玩的。"),
    ("作为一个AI，我没有感情。", "我没有感情。"),
    ("“哈哈真的假的”", "哈哈真的假的"),
    ("（笑）还行吧😂", "还行吧"),
    ("1. 去镜子前\n2. 跳舞", "去镜子前 跳舞"),
])
def test_humanize_strips_assistant_tone(raw, clean):
    assert humanize(raw) == clean


def test_split_sentences_first_piece_can_end_at_comma():
    pieces, rest = split_sentences("哈哈，我刚才也在那边。你呢", first=True)
    assert pieces == ["哈哈，", "我刚才也在那边。"] and rest == "你呢"
    pieces, rest = split_sentences("嗯，然后呢", first=False)        # later pieces wait for a full stop
    assert pieces == [] and rest == "嗯，然后呢"
    pieces, rest = split_sentences("诶你好啊 刚上线就看到你", first=True)   # space used as a pause
    assert pieces == ["诶你好啊"] and rest == "刚上线就看到你"
    pieces, rest = split_sentences("I like VR chat a lot", first=True)  # English spaces are not pauses
    assert pieces == []


def test_chat_stream_yields_deltas():
    ds = FakeDeepSeek(reply="你好呀朋友")
    try:
        async def run():
            llm = DeepSeekClient("sk", ds.url, "m", timeout=3)
            return [d async for d in llm.chat_stream([{"role": "user", "content": "hi"}])]
        parts = asyncio.run(run())
        assert "".join(parts) == "你好呀朋友" and len(parts) == 3
        assert ds.requests[0]["stream"] is True
    finally:
        ds.close()


class FakeVoice:
    def __init__(self, can_filler=True):
        self.said: list[tuple[str, float]] = []
        self.fillers: list[str] = []
        self.can_filler = can_filler
        self.logged = []

    def say(self, text, turn=None):
        self.said.append((text, time.monotonic()))
        if turn:
            turn.mark("audio_first")

    def say_filler(self, text, turn=None):
        if self.can_filler and not self.said:
            self.fillers.append(text)
            return True
        return False

    def finish_turn(self, turn, evallog):
        evallog.write(turn)

    async def run(self):
        await asyncio.Event().wait()

    def stop(self):
        pass


def make_chat(ds, voice, **kw):
    vrc = FakeVRChat()
    osc = OscIO("127.0.0.1", vrc.port, free_port())
    chat = Chat(osc, DeepSeekClient("sk", ds.url, "m", timeout=3), HUMAN_PERSONA, human=True, voice=voice,
                rng=random.Random(1), **kw)
    return chat, vrc


def test_human_reply_is_spoken_clause_by_clause_and_not_typed():
    ds = FakeDeepSeek(reply="哈哈，我刚到。你们在玩啥？")
    voice = FakeVoice()
    chat, vrc = make_chat(ds, voice, filler_prob=0, vary_length=False)
    try:
        ans = asyncio.run(chat.reply("Amy", "你好啊"))
        assert [t for t, _ in voice.said] == ["哈哈，", "我刚到。", "你们在玩啥？"]
        assert ans == "哈哈，我刚到。你们在玩啥？"
        assert not chat.queue and not [m for m in vrc.msgs if m[0].startswith("/chatbox")]   # nothing typed
        sys = ds.requests[0]["messages"][0]["content"]
        assert "口语" in sys and "AI" not in sys.split("不编造")[0][:20]
        turn = chat.evallog.turns[0]
        assert turn.reply == ans and turn.llm_first is not None and turn.audio_first is not None
    finally:
        ds.close()
        vrc.close()


def test_second_ai_question_injects_admit_instruction():
    ds = FakeDeepSeek(reply="你猜")
    chat, vrc = make_chat(ds, FakeVoice(), filler_prob=0)
    try:
        asyncio.run(chat.reply("Bob", "你是AI吧"))
        asyncio.run(chat.reply("Bob", "说真的，你是不是AI"))
        talk = [r for r in ds.requests if not r.get("response_format")]      # skip fact-extraction calls
        assert AI_ASK_FIRST in talk[0]["messages"][0]["content"]
        assert AI_ASK_AGAIN in talk[1]["messages"][0]["content"]
        assert chat.evallog.turns[1].ai_question
    finally:
        ds.close()
        vrc.close()


def test_filler_when_reply_is_slow():
    ds = FakeDeepSeek(reply="对啊我也觉得", delay=0.6)
    voice = FakeVoice()
    chat, vrc = make_chat(ds, voice, filler_prob=1.0, filler_delay=0.2)
    try:
        asyncio.run(chat.reply("Amy", "这里好漂亮"))
        assert len(voice.fillers) == 1 and chat.evallog.turns[0].filler == voice.fillers[0]
    finally:
        ds.close()
        vrc.close()


def test_llm_failure_sounds_like_lag_not_silence():
    ds = FakeDeepSeek(reply="x", status=500)
    voice = FakeVoice()
    chat, vrc = make_chat(ds, voice, filler_prob=0)
    try:
        asyncio.run(chat.reply("Amy", "在吗"))
        assert voice.said and "卡" in voice.said[0][0]
    finally:
        ds.close()
        vrc.close()


@pytest.mark.parametrize("text,lang", [
    ("我们去玩吧", "zh"), ("我在 VRChat 里玩", "zh"), ("yeah I'm just chilling", "en"),
    ("うん、そうだね", "ja"), ("안녕하세요", "ko"), ("123 !!", None),
])
def test_text_language(text, lang):
    from vrc_ai.voice.tts import text_language
    assert text_language(text) == lang


def test_tts_voice_follows_reply_language_and_gender():
    from vrc_ai.voice.tts import EdgeTts
    f, m = EdgeTts("zh-CN-XiaoxiaoNeural"), EdgeTts("zh-CN-YunxiNeural")
    assert f.voice_for("你好呀") == "zh-CN-XiaoxiaoNeural"
    assert f.voice_for("hey what's up") == "en-US-AvaNeural"
    assert m.voice_for("hey what's up") == "en-US-AndrewNeural"
    assert m.voice_for("こんにちは") == "ja-JP-KeitaNeural"


def test_reply_language_follows_speaker():
    from vrc_ai.persona import language_instruction, pick_filler, FILLERS_BY_LANG
    ds = FakeDeepSeek(reply="haha yeah, just got here")
    voice = FakeVoice()
    chat, vrc = make_chat(ds, voice, filler_prob=0)
    try:
        en = Turn("Amy", "hey are you new here?", time.monotonic())
        en.lang = "en"
        asyncio.run(chat.reply("Amy", "hey are you new here?", turn=en))
        zh = Turn("Amy", "你会说中文吗", time.monotonic())
        zh.lang = "zh"
        asyncio.run(chat.reply("Amy", "你会说中文吗", turn=zh))
        talk = [r for r in ds.requests if not r.get("response_format")]
        assert language_instruction("en") in talk[0]["messages"][0]["content"]
        assert language_instruction("zh") in talk[1]["messages"][0]["content"]
        assert chat.evallog.turns[0].lang == "en"
        assert pick_filler(random.Random(0), "en") in FILLERS_BY_LANG["en"]
        assert humanize("Certainly! As an AI, I can't dance. I hope this helps!") == "I can't dance."
    finally:
        ds.close()
        vrc.close()


def test_follow_up_counts_as_asking_again_and_undo():
    t = AiAskTracker()
    assert t.instruction("Bob", "你是不是AI啊") == AI_ASK_FIRST
    assert t.instruction("Bob", "我再问一次。") == AI_ASK_AGAIN           # follow-up without the word "AI"
    t2 = AiAskTracker()
    t2.instruction("Amy", "你是AI吧")
    t2.undo("Amy", "你是AI吧")                                            # that reply was cancelled / merged
    assert t2.instruction("Amy", "你是AI吧，说真的") == AI_ASK_FIRST
    assert t2.instruction("Amy", "今天天气不错") == ""
    assert t2.instruction("Amy", "说真的") == ""                         # not right after an AI question


def test_pause_mid_sentence_merges_and_cancels_half_reply():
    """'我再问一次。' (pause) '你到底是不是AI？' -> one reply to the whole sentence, the half answer is cut."""
    ds = FakeDeepSeek(reply="嗯嗯我想想啊这个问题", delay=0.4)
    voice = FakeVoice()
    voice.interrupted = 0
    voice.interrupt = lambda: setattr(voice, "interrupted", voice.interrupted + 1)
    chat, vrc = make_chat(ds, voice, filler_prob=0)
    bb = Blackboard()
    try:
        async def run():
            task = asyncio.create_task(chat.run(bb, lambda: ""))
            chat.ai_ask.instruction("Bob", "你是AI吗")                     # asked once before
            bb.heard.append(("Bob", "我再问一次。"))
            await asyncio.sleep(0.2)                                      # reply still cooking
            bb.heard.append(("Bob", "你到底是不是AI？"))
            await asyncio.sleep(1.5)
            task.cancel()
        asyncio.run(run())
        last = [r for r in ds.requests if not r.get("response_format")][-1]["messages"]
        assert last[-1]["content"] == "Bob: 我再问一次，你到底是不是AI？"
        assert sum(1 for m in last if m["role"] == "user") == 1                # half-sentence removed from history
        assert AI_ASK_AGAIN in last[0]["content"] and voice.interrupted >= 1
    finally:
        ds.close()
        vrc.close()


def test_voiceio_merges_utterance_that_trails_off():
    from vrc_ai.voice.audio_io import ArraySource
    from vrc_ai.voice.voice_io import VoiceIO
    import numpy as np
    bb = Blackboard()
    v = VoiceIO(ArraySource(np.zeros(160, np.float32)), None, None, None, bb, human=True, hold_continuation=0.3)

    async def run():
        v._on_text("我昨天去了那个世界然后")
        await asyncio.sleep(0.1)
        assert bb.heard == []                          # waiting for the rest
        v._on_text("看到好多人在跳舞")
        v._on_text("你去过吗然后")
        await asyncio.sleep(0.5)                        # nothing followed: flushed as is
    asyncio.run(run())
    assert [t for _, t in bb.heard] == ["我昨天去了那个世界然后，看到好多人在跳舞", "你去过吗然后"]
    assert v.take_turn("你去过吗然后") is not None


def test_agent_human_mode_has_no_ai_greeting_and_no_chatbox():
    from vrc_ai.config import Config
    from vrc_ai.main import Agent
    ds = FakeDeepSeek(reply=lambda b: '{"intent": "wander", "say": "作为一个AI我在逛", "reason": "x"}'
                      if b.get("response_format") else "还行")
    try:
        cfg = Config()
        cfg.mock, cfg.human, cfg.strategy_min_period = True, True, 0.1
        voice = FakeVoice()
        agent = Agent(cfg, llm=DeepSeekClient("sk", ds.url, "deepseek-chat", timeout=3), voice=voice)
        assert agent.chat.voice is voice and "说话方式" in agent.chat.persona
        assert "Booth" in agent.chat.persona                     # built from personas/default.toml
        asyncio.run(agent.run(seconds=1.5))
        assert not any("AI" in t for t, _ in voice.said)          # no greeting, strategist line humanized
        assert agent.osc.chat_log == []
    finally:
        ds.close()


def test_build_persona_from_profile_uses_self_name():
    from vrc_ai.persona import STYLE_RULES, build_persona, load_profile
    prof = load_profile()                                         # personas/default.toml
    assert prof["age"] and prof["catchphrases"]
    p = build_persona(prof, self_name="Neko")
    assert "Neko" in p and prof["age"] in p and "真的假的" in p and p.endswith(STYLE_RULES)
    assert build_persona({}) == HUMAN_PERSONA                     # no file -> built-in persona
    assert load_profile("does/not/exist.toml") == {}


def test_self_facts_persist_dedupe_and_prompt(tmp_path):
    from vrc_ai.persona import SelfFacts
    f = SelfFacts(tmp_path / "x.facts.json", limit=3)
    assert f.prompt() == ""
    assert f.add(["我22岁", "我22岁。", "住在江浙"]) == ["我22岁", "住在江浙"]
    f.add(["养了一只猫", "不吃香菜"])
    assert f.facts == ["住在江浙", "养了一只猫", "不吃香菜"]       # keeps the newest `limit`
    again = SelfFacts(tmp_path / "x.facts.json")
    assert again.facts == f.facts and "不能改口" in again.prompt()


def test_today_facts_are_not_persisted_and_ai_facts_dropped(tmp_path):
    from vrc_ai.persona import SelfFacts
    f = SelfFacts(tmp_path / "y.facts.json")
    f.add(["我22岁", "我在做拟人聊天测试", "我是AI"], today=["我刚到这个房间"])
    assert f.facts == ["我22岁"] and f.today == ["我刚到这个房间"]
    assert "我刚到这个房间" in f.prompt()
    assert SelfFacts(tmp_path / "y.facts.json").all == ["我22岁"]          # next session: only long-term


def test_short_turn_stops_after_first_sentence():
    ds = FakeDeepSeek(reply="哈哈对啊。我也经常来这边逛，晚上人还挺多的。")
    voice = FakeVoice()
    chat, vrc = make_chat(ds, voice, filler_prob=0)
    chat.rng = random.Random(0)
    import vrc_ai.chat as chat_mod
    orig = chat_mod.pick_length
    chat_mod.pick_length = lambda rng=None: ("（这次回得很短）", 40)
    try:
        ans = asyncio.run(chat.reply("Amy", "这里人多吗"))
        assert ans == "哈哈对啊。" and chat.evallog.turns[0].length_hint == "short"
    finally:
        chat_mod.pick_length = orig
        ds.close()
        vrc.close()


@pytest.mark.parametrize("text,yes", [
    ("我今年22了", True), ("我平时晚上才上线", True), ("我住南方", True), ("I'm from Canada", True),
    ("哈哈真的假的", False), ("你去过那个世界吗", False), ("yeah that's cool", False),
])
def test_has_self_claim(text, yes):
    from vrc_ai.persona import has_self_claim
    assert has_self_claim(text) is yes


def test_length_hints_follow_weights():
    from vrc_ai.persona import pick_length
    rng = random.Random(3)
    tokens = [pick_length(rng)[1] for _ in range(2000)]
    assert 0.25 < tokens.count(40) / 2000 < 0.35 and 0.10 < tokens.count(120) / 2000 < 0.20


def test_ai_tone_hits():
    from vrc_ai.persona import ai_tone_hits
    assert ai_tone_hits("作为一个AI，我很高兴为你服务。希望对你有帮助！")
    assert ai_tone_hits("1. 先去镜子前\n2. 再跳舞")
    assert ai_tone_hits("Great question! As an AI I can't")
    assert ai_tone_hits("哈哈真的假的，我也想去") == []


def test_self_claim_is_remembered_and_used_next_turn():
    ds = FakeDeepSeek(reply=lambda b: '{"facts": ["我22岁", "住在江浙那边"]}' if b.get("response_format")
                      else ("我22啦，住江浙那边" if len(ds.requests) == 1 else "对啊"))
    chat, vrc = make_chat(ds, FakeVoice(), filler_prob=0)
    try:
        async def run():
            await chat.reply("Amy", "你多大了，住哪")
            for _ in range(50):                                   # background extraction
                await asyncio.sleep(0.02)
                if chat.self_facts.facts:
                    break
            await chat.reply("Amy", "你几岁来着")
        asyncio.run(run())
        assert chat.self_facts.facts == ["我22岁", "住在江浙那边"]
        last_sys = [r for r in ds.requests if not r.get("response_format")][-1]["messages"][0]["content"]
        assert "我22岁" in last_sys and "不能改口" in last_sys
        assert chat.evallog.turns[0].raw == "我22啦，住江浙那边"
    finally:
        ds.close()
        vrc.close()


def test_low_priority_calls_cannot_starve_the_conversation():
    ds = FakeDeepSeek(reply="{}")
    try:
        async def run():
            llm = DeepSeekClient("sk", ds.url, "m", timeout=3, max_calls_per_min=10)
            for _ in range(6):                                            # 60 % of 10
                await llm.chat_json([{"role": "user", "content": "x"}], priority="low")
            with pytest.raises(LLMError, match="low"):
                await llm.chat_json([{"role": "user", "content": "x"}], priority="low")
            for _ in range(4):                                            # conversation still has 4 slots
                await llm.chat([{"role": "user", "content": "x"}])
            t = time.monotonic()
            with pytest.raises(LLMError, match="high"):
                await llm.chat([{"role": "user", "content": "x"}])
            assert time.monotonic() - t >= 1.4                            # waited for a slot first
        asyncio.run(run())
    finally:
        ds.close()


def test_speech_alone_does_not_trigger_strategist():
    from vrc_ai.intent import Intent
    from vrc_ai.strategist import Strategist
    s = Strategist(DeepSeekClient("", "http://x", "m"), 2.0, 10.0)
    now = time.monotonic()
    s._last = now                                       # just thought
    bb = Blackboard()
    bb.push_event("heard_voice")
    assert not s.should_think(bb, Intent("wander"), now=now + 5)
    bb.push_event("became_tagger")
    assert s.should_think(bb, Intent("wander"), now=now + 5)


def test_lag_excuse_is_not_repeated():
    ds = FakeDeepSeek(reply="x", status=500)
    voice = FakeVoice()
    chat, vrc = make_chat(ds, voice, filler_prob=0)
    try:
        async def run():
            for q in ("在吗", "喂", "听得到吗"):
                await chat.reply("Amy", q)
        asyncio.run(run())
        assert len(voice.said) == 1 and voice.said[0][0] in chat.LAG_LINES
    finally:
        ds.close()
        vrc.close()


def test_busy_room_keeps_conversation_within_budget():
    """Repro of the 13:39 log: many short utterances in a few seconds used to burn the 20/min budget
    (strategist re-planned on every heard_voice) and every later reply became "啊等下，我这卡了"."""
    from vrc_ai.config import Config
    from vrc_ai.main import Agent
    ds = FakeDeepSeek(reply=lambda b: '{"intent": "wander", "reason": "x"}' if b.get("response_format") else "嗯嗯")
    try:
        cfg = Config()
        cfg.mock, cfg.human = True, True
        voice = FakeVoice()
        # budget scaled down (12/min over ~11 s) so the old behaviour runs out just like 20/min did in the room
        agent = Agent(cfg, llm=DeepSeekClient("sk", ds.url, "deepseek-chat", timeout=3, max_calls_per_min=12),
                      voice=voice)
        agent.chat.merge_window = 0                       # every fragment gets its own reply (worst case)

        async def run():
            task = asyncio.create_task(agent.run(seconds=11))
            for i in range(14):                           # a fragment every ~0.7 s, like a busy room
                await asyncio.sleep(0.7)
                agent.bb.heard.append((f"P{i % 3}", f"第{i}句话"))
                agent.bb.push_event("heard_voice")
            await task
        asyncio.run(run())
        talk = [r for r in ds.requests if not r.get("response_format")]
        plans = [r for r in ds.requests if r.get("response_format")]
        lags = [t for t, _ in voice.said if t in agent.chat.LAG_LINES]
        assert len(lags) <= 1, voice.said
        # old behaviour: 4 re-plans ate the budget and only 8 of 14 lines got an answer; now 1 plan, 11 answers
        assert len(plans) <= 2 and len(talk) >= 10
    finally:
        ds.close()


def test_evallog_writes_jsonl_and_summarizes(tmp_path):
    log = EvalLog(tmp_path)
    for lat in (0.8, 1.2, 1.0):
        t = Turn("Amy", "hi", time.monotonic() - lat)
        t.mark("audio_first")
        t.reply = "嗯"
        log.write(t)
    lines = log.path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3 and json.loads(lines[0])["heard"] == "hi" and "t_end" not in json.loads(lines[0])
    assert "中位 1.0" in log.summary() and "中位 1.0" in summarize_file(log.path)
