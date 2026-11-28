"""Text-to-speech backends. All return (float32 mono audio, sample_rate)."""
from __future__ import annotations

import io
import re
import subprocess
import wave
from typing import Protocol

import numpy as np


def speakable(text: str, limit: int = 120) -> str:
    """Strip things that sound bad when read aloud (emoji, URLs, markdown)."""
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"[*_#`>\[\]]", "", text)
    text = re.sub(r"[\U0001F000-\U0001FFFF☀-➿]", "", text)
    return " ".join(text.split())[:limit]


VOICES = {   # language -> (female, male) Edge voices; override with VRC_TTS_VOICE_EN / _JA / _KO
    "en": ("en-US-AvaNeural", "en-US-AndrewNeural"),
    "ja": ("ja-JP-NanamiNeural", "ja-JP-KeitaNeural"),
    "ko": ("ko-KR-SunHiNeural", "ko-KR-InJoonNeural"),
}
_MALE_ZH = ("Yunxi", "Yunjian", "Yunyang", "Yunfeng", "Yunhao", "Yunye", "Yunze")


def text_language(text: str) -> str | None:
    """Rough script-based language of a reply: ko (Hangul), ja (kana), zh (Han), en (Latin letters)."""
    hangul = len(re.findall(r"[가-힯]", text))
    kana = len(re.findall(r"[぀-ヿ]", text))
    han = len(re.findall(r"[一-鿿]", text))
    latin = len(re.findall(r"[A-Za-z]", text))
    if hangul:
        return "ko"
    if kana:
        return "ja"
    if han and han * 3 >= latin:          # Chinese with a few English words ("VRChat") is still Chinese
        return "zh"
    if latin:
        return "en"
    return None


class TtsBackend(Protocol):
    async def synth(self, text: str) -> tuple[np.ndarray, int]: ...


class EdgeTts:
    """Microsoft Edge online voices (free, needs internet). Good Chinese voices, e.g.
    zh-CN-XiaoxiaoNeural (female), zh-CN-YunxiNeural (male), zh-CN-XiaoyiNeural (cute)."""

    def __init__(self, voice: str = "zh-CN-XiaoxiaoNeural", rate: str = "+10%", sr: int = 48000,
                 cafile: str | None = None):
        """cafile: extra CA bundle for networks with a TLS-inspecting proxy (env EDGE_TTS_CAFILE)."""
        import os
        self.voice, self.rate, self.sr = voice, rate, sr
        cafile = cafile or os.environ.get("EDGE_TTS_CAFILE")
        if cafile:
            import ssl

            import edge_tts.communicate as ec      # edge-tts pins certifi; no public option for this
            ec._SSL_CTX = ssl.create_default_context(cafile=cafile)

    def voice_for(self, text: str) -> str:
        """Same speaker, other language: pick a voice that matches the reply's language (same gender)."""
        lang = text_language(text)
        if lang == "zh" or lang is None:
            return self.voice
        male = any(m in self.voice for m in _MALE_ZH)
        import os
        return os.environ.get(f"VRC_TTS_VOICE_{lang.upper()}") or VOICES[lang][1 if male else 0]

    async def synth(self, text: str) -> tuple[np.ndarray, int]:
        import edge_tts
        import miniaudio
        comm = edge_tts.Communicate(text, self.voice_for(text), rate=self.rate)
        mp3 = b"".join([c["data"] async for c in comm.stream() if c["type"] == "audio"])
        d = miniaudio.decode(mp3, output_format=miniaudio.SampleFormat.FLOAT32, nchannels=1, sample_rate=self.sr)
        return np.asarray(d.samples, dtype=np.float32), self.sr


def _wav_to_array(data: bytes) -> tuple[np.ndarray, int]:
    with wave.open(io.BytesIO(data)) as w:
        sr, n, ch, width = w.getframerate(), w.getnframes(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(n)
    a = np.frombuffer(raw, dtype=np.int16 if width == 2 else np.uint8).astype(np.float32)
    a = a / 32768.0 if width == 2 else (a - 128) / 128.0
    if ch > 1:
        a = a.reshape(-1, ch).mean(axis=1)
    return a, sr


class EspeakTts:
    """Offline fallback (robotic). Linux: apt install espeak-ng; Windows: install espeak-ng and add to PATH."""

    def __init__(self, voice: str = "cmn", speed: int = 170, exe: str = "espeak-ng"):
        self.voice, self.speed, self.exe = voice, speed, exe

    async def synth(self, text: str) -> tuple[np.ndarray, int]:
        import asyncio
        out = await asyncio.to_thread(subprocess.run, [self.exe, "-v", self.voice, "-s", str(self.speed),
                                                       "--stdout", text], capture_output=True, check=True)
        return _wav_to_array(out.stdout)


class Pyttsx3Tts:
    """Offline, uses the OS voice (Windows SAPI has a Chinese voice on Chinese Windows)."""

    def __init__(self, rate: int = 180):
        self.rate = rate

    async def synth(self, text: str) -> tuple[np.ndarray, int]:
        import asyncio
        import os
        import tempfile

        def run():
            import pyttsx3
            eng = pyttsx3.init()
            eng.setProperty("rate", self.rate)
            path = os.path.join(tempfile.gettempdir(), "vrc_ai_tts.wav")
            eng.save_to_file(text, path)
            eng.runAndWait()
            with open(path, "rb") as f:
                return _wav_to_array(f.read())
        return await asyncio.to_thread(run)


def make_tts(kind: str, voice: str | None = None) -> TtsBackend:
    if kind == "espeak":
        return EspeakTts(voice or "cmn")
    if kind == "pyttsx3":
        return Pyttsx3Tts()
    return EdgeTts(voice or "zh-CN-XiaoxiaoNeural")
