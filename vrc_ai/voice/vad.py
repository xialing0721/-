"""Energy-based voice activity detection with an adaptive noise floor (numpy only)."""
from __future__ import annotations

import numpy as np


class EnergyVAD:
    """Feed fixed-size float32 frames; get back complete utterances.

    A frame is speech when its RMS is `ratio` x above the running noise floor (and above `min_rms`).
    An utterance ends after `hangover` seconds of non-speech.
    """

    def __init__(self, sr: int = 16000, frame_ms: int = 30, ratio: float = 3.0, min_rms: float = 0.01,
                 hangover: float = 0.6, min_speech: float = 0.35, max_utt: float = 15.0, pre_roll: float = 0.2):
        self.sr, self.frame = sr, int(sr * frame_ms / 1000)
        self.ratio, self.min_rms = ratio, min_rms
        self.hang_frames = int(hangover * 1000 / frame_ms)
        self.min_frames = int(min_speech * 1000 / frame_ms)
        self.max_frames = int(max_utt * 1000 / frame_ms)
        self.pre_frames = int(pre_roll * 1000 / frame_ms)
        self.noise = min_rms / 2
        self.warmup = int(300 / frame_ms)          # first 0.3 s calibrates the noise floor
        self._seen = 0
        self._buf: list[np.ndarray] = []
        self._pre: list[np.ndarray] = []
        self._speech_frames = 0
        self._silence = 0
        self.active = False

    def reset(self) -> None:
        """Forget the current utterance (keeps the learned noise floor)."""
        self._buf, self._pre, self._speech_frames, self._silence, self.active = [], [], 0, 0, False

    def is_speech(self, frame: np.ndarray) -> bool:
        rms = float(np.sqrt(np.mean(frame.astype(np.float32) ** 2)) + 1e-9)
        self._seen += 1
        if self._seen <= self.warmup:
            self.noise = rms if self._seen == 1 else self.noise + (rms - self.noise) / self._seen
            return False
        speech = rms > max(self.min_rms, self.noise * self.ratio)
        # floor falls fast and rises slowly, so a constantly loud room is learned as noise (~3 s)
        self.noise += (rms - self.noise) * (0.1 if rms < self.noise else 0.01)
        return speech

    def push(self, frame: np.ndarray) -> np.ndarray | None:
        speech = self.is_speech(frame)
        if not self.active:
            self._pre = (self._pre + [frame])[-self.pre_frames:] if self.pre_frames else []
            if speech:
                self.active, self._buf, self._speech_frames, self._silence = True, list(self._pre), 0, 0
            else:
                return None
        self._buf.append(frame)
        if speech:
            self._speech_frames += 1
            self._silence = 0
        else:
            self._silence += 1
        if self._silence >= self.hang_frames or len(self._buf) >= self.max_frames:
            utt, enough = np.concatenate(self._buf), self._speech_frames >= self.min_frames
            self.active, self._buf, self._pre = False, [], []
            return utt if enough else None
        return None

    def feed(self, audio: np.ndarray) -> list[np.ndarray]:
        """Convenience: split a long buffer into frames and return all finished utterances."""
        out = []
        for i in range(0, len(audio) - self.frame + 1, self.frame):
            u = self.push(audio[i:i + self.frame])
            if u is not None:
                out.append(u)
        return out
