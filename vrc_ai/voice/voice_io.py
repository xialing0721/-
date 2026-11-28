"""VoiceIO: background listening (VAD + STT) and a speaking pipeline (TTS -> output device).

Half-duplex: while the AI is talking, incoming audio is ignored so it never answers itself.
Speaking is pipelined: the next clause is synthesised while the current one plays.
Human mode extras: pre-synthesised fillers ("嗯…") that play instantly, merging an utterance that trails off
("然后…") with the next one, and per-turn latency marks for the evaluation log.
"""
from __future__ import annotations

import asyncio
import logging
import re
import threading
import time

import numpy as np

from ..blackboard import Blackboard
from ..evallog import EvalLog, Turn
from .audio_io import resample
from .tts import speakable
from .vad import EnergyVAD

log = logging.getLogger(__name__)

# The speaker is probably not done: wait a moment for the rest before replying.
_CONTINUES = re.compile(r"(然后|就是|那个|所以|但是|而且|因为|还有|嗯+|呃+|额+|and|so|but|um+|uh+)[，,…\.\s]*$", re.I)


def guess_speaker(bb: Blackboard, max_dist: float = 6.0) -> str:
    """Audio has no name attached; best guess is the closest visible player."""
    p = bb.nearest("player")
    return p.name if p and p.distance <= max_dist else "附近的人"


class Line(str):
    """A queued sentence; carries the conversation turn it belongs to (for latency marks)."""
    turn: Turn | None = None


class VoiceIO:
    def __init__(self, source, stt, tts, speaker, bb: Blackboard, *, sr: int = 16000,
                 tail: float = 0.4, max_queue: int = 3, hangover: float = 0.6, human: bool = False,
                 hold_continuation: float = 1.2):
        self.source, self.stt, self.tts, self.speaker, self.bb = source, stt, tts, speaker, bb
        self.sr, self.tail = sr, tail
        self.vad = EnergyVAD(sr=sr, frame_ms=int(source.frame * 1000 / sr), hangover=hangover)
        self.hangover = hangover
        self.human = human
        self.hold_continuation = hold_continuation if human else 0.0
        # Listening through a headphone loopback never hears our own voice (it goes to VRChat's mic), so keep
        # listening while talking: the other person can finish their sentence or talk over us.
        self.full_duplex = bool(getattr(source, "loopback", False))
        self.speaking = threading.Event()
        self._mute_until = 0.0
        self._stop = threading.Event()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._say_q: asyncio.Queue[Line] | None = None
        self._play_q: asyncio.Queue | None = None
        self.max_queue = max_queue
        self.heard_log: list[str] = []
        self.spoken: list[str] = []
        self._threads: list[threading.Thread] = []
        self._turns: dict[str, Turn] = {}
        self._pending: tuple[str, float, str | None] | None = None      # (text, t_end) held because it trailed off
        self._pending_handle: asyncio.TimerHandle | None = None
        self._to_log: list[tuple[Turn, EvalLog]] = []
        self.fillers: dict[str, tuple[np.ndarray, int]] = {}

    # ---------------- hearing ----------------
    def _emit(self, text: str, t_end: float, t_stt: float, lang: str | None = None) -> None:
        who = guess_speaker(self.bb)
        turn = Turn(who, text, t_end)
        turn.stt = round(t_stt - t_end, 3)
        turn.lang = lang or ""
        self._turns[text] = turn
        self.bb.heard.append((who, text))
        self.bb.push_event("heard_voice")
        self.heard_log.append(text)
        log.info("heard %s: %s (stt %.2fs)", who, text, turn.stt)

    def _flush_pending(self) -> None:
        if self._pending:
            text, t_end, lang = self._pending
            self._pending = None
            self._emit(text, t_end, time.monotonic(), lang)

    def _on_text(self, text: str, t_end: float | None = None, t_stt: float | None = None,
                 lang: str | None = None) -> None:
        now = time.monotonic()
        t_end = now if t_end is None else t_end
        t_stt = now if t_stt is None else t_stt
        if self._pending_handle:
            self._pending_handle.cancel()
            self._pending_handle = None
        if self._pending:                                   # the rest of a sentence that trailed off
            text = self._pending[0].rstrip("，,… ") + "，" + text
            self._pending = None
        if self.hold_continuation and _CONTINUES.search(text):
            self._pending = (text, t_end, lang)
            self._pending_handle = asyncio.get_running_loop().call_later(self.hold_continuation, self._flush_pending)
            return
        self._emit(text, t_end, t_stt, lang)

    def take_turn(self, text: str) -> Turn | None:
        return self._turns.pop(text, None)

    def _listen(self) -> None:
        self.source.start()
        try:
            for frame in self.source.frames():
                if self._stop.is_set():
                    break
                if frame is None:
                    continue
                if not self.full_duplex and (self.speaking.is_set() or time.monotonic() < self._mute_until):
                    self.vad.reset()                 # half-duplex: drop our own voice
                    continue
                utt = self.vad.push(frame)
                if utt is None:
                    continue
                t_end = time.monotonic() - self.hangover     # they actually stopped this long ago
                try:
                    text = self.stt.transcribe(utt, self.sr)
                except Exception as e:
                    log.warning("stt failed: %s", e)
                    continue
                if text and self._loop:
                    lang = getattr(self.stt, "last_language", None)
                    self._loop.call_soon_threadsafe(self._on_text, text, t_end, time.monotonic(), lang)
        finally:
            self.source.stop()

    # ---------------- speaking ----------------
    def say(self, text: str, turn: Turn | None = None) -> None:
        text = speakable(text)
        if not text or self._say_q is None:
            return
        line = Line(text)
        line.turn = turn
        while self._say_q.qsize() >= self.max_queue:     # stale speech is worse than no speech
            self._say_q.get_nowait()
        self._say_q.put_nowait(line)

    def say_filler(self, text: str, turn: Turn | None = None) -> bool:
        """Play a pre-synthesised filler right now, if nothing else is being said. Returns True if played."""
        if text not in self.fillers or self._play_q is None or self.speaking.is_set() \
                or not self._play_q.empty() or not self._say_q.empty():
            return False
        audio, sr = self.fillers[text]
        line = Line(text)
        line.turn = turn
        self._play_q.put_nowait((audio, sr, line))
        return True

    def interrupt(self) -> None:
        """Drop everything queued and cut the current sentence (someone kept talking / talked over us)."""
        for q in (self._say_q, self._play_q):
            while q is not None and not q.empty():
                q.get_nowait()
        self._interrupted = True
        if self.speaking.is_set() and hasattr(self.speaker, "stop"):
            try:
                self.speaker.stop()
            except Exception as e:
                log.debug("speaker stop failed: %s", e)

    _interrupted = False

    def finish_turn(self, turn: Turn, evallog: EvalLog) -> None:
        """Log the turn once everything queued for it has been played (audio_first is known then)."""
        self._to_log.append((turn, evallog))
        self._maybe_write_logs()

    def _maybe_write_logs(self) -> None:
        if self._to_log and not self.speaking.is_set() and (self._say_q is None or self._say_q.empty()) \
                and (self._play_q is None or self._play_q.empty()) and not self._synthesising:
            for turn, ev in self._to_log:
                ev.write(turn)
            self._to_log.clear()

    _synthesising = False

    async def _synth_loop(self) -> None:
        while True:
            line = await self._say_q.get()
            self._synthesising = True
            self._interrupted = False
            try:
                audio, sr = await self.tts.synth(str(line))
            except Exception as e:
                log.warning("tts failed: %s", e)
                continue
            finally:
                self._synthesising = False
            if not self._interrupted:                     # interrupted while synthesising: drop it
                await self._play_q.put((audio, sr, line))

    async def _play_loop(self) -> None:
        while True:
            audio, sr, line = await self._play_q.get()
            if line.turn is not None:
                line.turn.mark("audio_first")
            self.speaking.set()
            try:
                await asyncio.to_thread(self.speaker.play, audio, sr)
                self.spoken.append(str(line))
            except Exception as e:
                log.warning("audio output failed: %s", e)
            finally:
                self._mute_until = time.monotonic() + self.tail
                self.speaking.clear()
            self._maybe_write_logs()

    async def _prepare_fillers(self) -> None:
        from ..persona import FILLERS
        for f in FILLERS:
            try:
                self.fillers[f] = await self.tts.synth(f)
            except Exception as e:
                log.warning("filler %r not synthesised: %s", f, e)

    # ---------------- lifecycle ----------------
    async def run(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._say_q = asyncio.Queue()
        self._play_q = asyncio.Queue()
        if hasattr(self.stt, "warmup"):
            await asyncio.to_thread(self.stt.warmup)
        t = threading.Thread(target=self._listen, daemon=True, name="voice-listen")
        t.start()
        self._threads.append(t)
        workers = [asyncio.create_task(self._synth_loop()), asyncio.create_task(self._play_loop())]
        if self.human and self.tts is not None:
            workers.append(asyncio.create_task(self._prepare_fillers()))
        try:
            await asyncio.gather(*workers)
        finally:
            for w in workers:
                w.cancel()
            self._stop.set()

    def stop(self) -> None:
        self._stop.set()


def to_16k(audio: np.ndarray, sr: int) -> np.ndarray:
    return resample(audio, sr, 16000)
