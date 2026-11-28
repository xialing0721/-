import asyncio
import shutil
import threading
import time

import numpy as np
import pytest

from vrc_ai.blackboard import Blackboard, Entity
from vrc_ai.voice.audio_io import ArraySource, find_device, resample
from vrc_ai.voice.stt import clean_transcript
from vrc_ai.voice.tts import EspeakTts, speakable
from vrc_ai.voice.vad import EnergyVAD
from vrc_ai.voice.voice_io import VoiceIO, guess_speaker

SR = 16000
need_espeak = pytest.mark.skipif(not shutil.which("espeak-ng"), reason="espeak-ng not installed")


def tone(sec, amp=0.3, f=220):
    t = np.arange(int(sec * SR)) / SR
    return (amp * np.sin(2 * np.pi * f * t)).astype(np.float32)


def noise(sec, amp=0.003, seed=0):
    return (np.random.default_rng(seed).standard_normal(int(sec * SR)) * amp).astype(np.float32)


# ---------- VAD ----------
def test_vad_splits_two_utterances_and_ignores_noise():
    audio = np.concatenate([noise(1), tone(0.8) + noise(0.8), noise(1.2), tone(1.2) + noise(1.2), noise(1.0)])
    utts = EnergyVAD().feed(audio)
    assert len(utts) == 2
    assert 0.8 <= len(utts[0]) / SR <= 1.8 and 1.2 <= len(utts[1]) / SR <= 2.2


def test_vad_drops_clicks_and_caps_length():
    v = EnergyVAD(max_utt=2.0)
    assert v.feed(np.concatenate([noise(1), tone(0.06), noise(1)])) == []     # 60 ms click
    long = v.feed(np.concatenate([noise(0.5), tone(5), noise(1)]))
    assert long and len(long[0]) / SR <= 2.05


def test_vad_adapts_to_loud_background():
    audio = np.concatenate([noise(2, amp=0.03), tone(1, amp=0.4) + noise(1, amp=0.03), noise(1.5, amp=0.03)])
    assert len(EnergyVAD().feed(audio)) == 1


# ---------- text helpers ----------
@pytest.mark.parametrize("t,ok", [("你好呀", True), ("字幕由Amara.org社区提供", False), ("谢谢观看", False),
                                  ("嗯", False), ("  hello   there ", True)])
def test_clean_transcript(t, ok):
    assert (clean_transcript(t) is not None) == ok


def test_speakable_strips_noise():
    assert speakable("看这个 https://x.com **好棒** 😀") == "看这个 好棒"


def test_find_device():
    devs = [{"name": "Speakers (Realtek)", "max_input_channels": 0, "max_output_channels": 2},
            {"name": "CABLE Output (VB-Audio)", "max_input_channels": 2, "max_output_channels": 0},
            {"name": "CABLE Input (VB-Audio)", "max_input_channels": 0, "max_output_channels": 2}]
    assert find_device("cable output", "input", devs) == 1
    assert find_device("CABLE Input", "output", devs) == 2
    assert find_device(None, "input", devs) is None
    with pytest.raises(ValueError, match="available"):
        find_device("CABLE Input", "input", devs)


def test_guess_speaker():
    bb = Blackboard()
    assert guess_speaker(bb) == "附近的人"
    bb.entities = [Entity("Alice", 3, 0, {"player"}), Entity("Bob", 9, 0, {"player"})]
    assert guess_speaker(bb) == "Alice"


# ---------- real TTS -> STT ----------
@pytest.fixture(scope="module")
def whisper():
    pytest.importorskip("faster_whisper")
    from vrc_ai.voice.stt import WhisperStt
    try:
        return WhisperStt("tiny", language="en", device="cpu")
    except Exception as e:          # offline and no cached model
        pytest.skip(f"whisper model unavailable: {e}")


def speech(text, voice="en-us"):
    audio, sr = asyncio.run(EspeakTts(voice, speed=150).synth(text))
    return resample(audio, sr, SR)


@need_espeak
def test_espeak_tts_produces_audio():
    a, sr = asyncio.run(EspeakTts("cmn").synth("你好，我是AI"))
    assert sr > 8000 and len(a) / sr > 0.5 and np.abs(a).max() > 0.05


@need_espeak
def test_whisper_transcribes_speech(whisper):
    text = whisper.transcribe(speech("Hello, can you hear me?"))
    assert text and "hear" in text.lower()
    assert whisper.transcribe(noise(2)) is None


class FakeSpeaker:
    def __init__(self):
        self.played = []

    def play(self, audio, sr):
        self.played.append((len(audio) / sr))
        time.sleep(min(0.3, len(audio) / sr))


@need_espeak
def test_voiceio_hears_and_speaks(whisper):
    """Mic audio -> VAD -> Whisper -> bb.heard; say() -> TTS -> speaker, with half-duplex muting."""
    mic = np.concatenate([noise(0.8), speech("What game are we playing?"), noise(1.5)])
    bb = Blackboard(entities=[Entity("Alice", 2, 10, {"player"})])
    spk = FakeSpeaker()
    v = VoiceIO(ArraySource(mic), whisper, EspeakTts("en-us"), spk, bb)

    async def run():
        task = asyncio.create_task(v.run())
        for _ in range(200):
            await asyncio.sleep(0.05)
            if bb.heard:
                break
        v.say("We are playing tag!")
        for _ in range(100):
            await asyncio.sleep(0.05)
            if v.spoken:
                break
        task.cancel()
        v.stop()
    asyncio.run(run())
    assert bb.heard and bb.heard[0][0] == "Alice" and "game" in bb.heard[0][1].lower()
    assert "heard_voice" in bb.events
    assert v.spoken == ["We are playing tag!"] and spk.played[0] > 0.5


def test_half_duplex_ignores_audio_while_speaking():
    class CountingStt:
        calls = 0

        def transcribe(self, audio, sr=16000):
            CountingStt.calls += 1
            return "should not happen"
    mic = np.concatenate([noise(0.5), tone(1.0) + noise(1.0), noise(1.0)])
    v = VoiceIO(ArraySource(mic), CountingStt(), None, FakeSpeaker(), Blackboard())
    v.speaking.set()                                   # AI is talking the whole time
    v._loop = asyncio.new_event_loop()
    t = threading.Thread(target=v._listen, daemon=True)
    t.start()
    time.sleep(0.5)
    v.stop()
    assert CountingStt.calls == 0


def test_say_queue_drops_stale_lines():
    v = VoiceIO(ArraySource(noise(0.1)), None, None, FakeSpeaker(), Blackboard(), max_queue=2)
    v._say_q = asyncio.Queue()
    for i in range(5):
        v.say(f"line {i}")
    assert v._say_q.qsize() == 2 and v._say_q.get_nowait() == "line 3"


# ---------- whole agent: someone speaks -> DeepSeek replies -> chatbox + voice ----------
@need_espeak
def test_agent_voice_conversation(whisper):
    from test_integration import FakeDeepSeek
    from vrc_ai.config import Config
    from vrc_ai.deepseek import DeepSeekClient
    from vrc_ai.main import Agent

    ds = FakeDeepSeek(reply=lambda body: ('{"intent": "wander", "reason": "x"}'
                                          if body.get("response_format") else "我们在玩鬼抓人哦！"))
    try:
        cfg = Config()
        cfg.mock = True
        bb_audio = np.concatenate([noise(0.5), speech("Hello robot, what are you doing?"), noise(1.5)])
        spk = FakeSpeaker()
        agent = Agent(cfg, llm=DeepSeekClient("sk", ds.url, "deepseek-chat", timeout=3))
        agent.voice = VoiceIO(ArraySource(bb_audio), whisper, EspeakTts("cmn"), spk, agent.bb)
        agent.chat.on_say.append(agent.voice.say)
        asyncio.run(agent.run(seconds=8))
        chat_reqs = [r for r in ds.requests if not r.get("response_format")]
        assert chat_reqs and "robot" in chat_reqs[0]["messages"][-1]["content"].lower()
        boxes = agent.osc.chat_log
        assert any("鬼抓人" in b for b in boxes)
        assert "我们在玩鬼抓人哦！" in agent.voice.spoken
        assert any("AI" in s for s in agent.voice.spoken)          # greeting spoken too
    finally:
        ds.close()


# ---------- Chinese round trip with real Edge voices (needs internet; skipped offline) ----------
@pytest.fixture(scope="module")
def whisper_zh():
    pytest.importorskip("faster_whisper")
    from vrc_ai.voice.stt import WhisperStt
    try:
        stt = WhisperStt("small", language="zh", device="cpu")
        stt.transcribe(np.random.randn(16000).astype(np.float32) * 0.01)   # MKL allocates on first decode
        return stt
    except Exception as e:      # model download / "mkl_malloc" when Windows' commit limit is exhausted
        pytest.skip(f"whisper model unavailable: {e}")


def test_chinese_edge_tts_to_whisper(whisper_zh):
    import os
    from vrc_ai.voice.tts import EdgeTts
    if os.path.exists("/root/.ccr/ca-bundle.crt"):
        os.environ.setdefault("EDGE_TTS_CAFILE", "/root/.ccr/ca-bundle.crt")
    tts = EdgeTts()
    try:
        audio, sr = asyncio.run(tts.synth("快跑，鬼来了！"))
    except Exception as e:
        pytest.skip(f"edge-tts unreachable: {e}")
    text = whisper_zh.transcribe(resample(audio, sr, SR))
    assert text and "快跑" in text and "鬼来了" in text          # simplified, not 鬼來了
