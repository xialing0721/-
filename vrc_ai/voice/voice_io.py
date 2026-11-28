"""VoiceIO: background listening (VAD + STT) and a speaking queue (TTS -> output device).

Half-duplex: while the AI is talking, incoming audio is ignored so it never answers itself.
"""
from __future__ import annotations

import asyncio
import logging
import threading
import time

import numpy as np

from ..blackboard import Blackboard
from .audio_io import resample
from .tts import speakable
from .vad import EnergyVAD

log = logging.getLogger(__name__)


def guess_speaker(bb: Blackboard, max_dist: float = 6.0) -> str:
    """Audio has no name attached; best guess is the closest visible player."""
    p = bb.nearest("player")
    return p.name if p and p.distance <= max_dist else "附近的人"


class VoiceIO:
    def __init__(self, source, stt, tts, speaker, bb: Blackboard, *, sr: int = 16000,
                 tail: float = 0.4, max_queue: int = 3):
        self.source, self.stt, self.tts, self.speaker, self.bb = source, stt, tts, speaker, bb
        self.sr, self.tail = sr, tail
        self.vad = EnergyVAD(sr=sr, frame_ms=int(source.frame * 1000 / sr))
        self.speaking = threading.Event()
        self._mute_until = 0.0
        self._stop = threading.Event()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._say_q: asyncio.Queue[str] | None = None
        self.max_queue = max_queue
        self.heard_log: list[str] = []
        self.spoken: list[str] = []
        self._threads: list[threading.Thread] = []

    # ---------------- hearing ----------------
    def _on_text(self, text: str) -> None:
        who = guess_speaker(self.bb)
        self.bb.heard.append((who, text))
        self.bb.push_event("heard_voice")
        self.heard_log.append(text)
        log.info("heard %s: %s", who, text)

    def _listen(self) -> None:
        self.source.start()
        try:
            for frame in self.source.frames():
                if self._stop.is_set():
                    break
                if frame is None:
                    continue
                if self.speaking.is_set() or time.monotonic() < self._mute_until:
                    self.vad.reset()                 # half-duplex: drop our own voice
                    continue
                utt = self.vad.push(frame)
                if utt is None:
                    continue
                try:
                    text = self.stt.transcribe(utt, self.sr)
                except Exception as e:
                    log.warning("stt failed: %s", e)
                    continue
                if text and self._loop:
                    self._loop.call_soon_threadsafe(self._on_text, text)
        finally:
            self.source.stop()

    # ---------------- speaking ----------------
    def say(self, text: str) -> None:
        text = speakable(text)
        if not text or self._say_q is None:
            return
        while self._say_q.qsize() >= self.max_queue:     # stale speech is worse than no speech
            self._say_q.get_nowait()
        self._say_q.put_nowait(text)

    async def _speak_loop(self) -> None:
        while True:
            text = await self._say_q.get()
            try:
                audio, sr = await self.tts.synth(text)
            except Exception as e:
                log.warning("tts failed: %s", e)
                continue
            self.speaking.set()
            try:
                await asyncio.to_thread(self.speaker.play, audio, sr)
                self.spoken.append(text)
            except Exception as e:
                log.warning("audio output failed: %s", e)
            finally:
                self._mute_until = time.monotonic() + self.tail
                self.speaking.clear()

    # ---------------- lifecycle ----------------
    async def run(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._say_q = asyncio.Queue()
        t = threading.Thread(target=self._listen, daemon=True, name="voice-listen")
        t.start()
        self._threads.append(t)
        try:
            await self._speak_loop()
        finally:
            self._stop.set()

    def stop(self) -> None:
        self._stop.set()


def to_16k(audio: np.ndarray, sr: int) -> np.ndarray:
    return resample(audio, sr, 16000)
