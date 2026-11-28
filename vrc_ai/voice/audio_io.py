"""Audio devices (sounddevice / PortAudio). Kept tiny so tests can swap in fakes."""
from __future__ import annotations

import queue
from typing import Iterator

import numpy as np


def find_device(name: str | None, kind: str = "input", devices=None) -> int | None:
    """Pick a device by (case-insensitive) substring, e.g. "CABLE-B Output". None = system default."""
    if not name:
        return None
    if devices is None:
        import sounddevice as sd
        devices = sd.query_devices()
    key = "max_input_channels" if kind == "input" else "max_output_channels"
    for i, d in enumerate(devices):
        if name.lower() in d["name"].lower() and d[key] > 0:
            return i
    names = [d["name"] for d in devices if d[key] > 0]
    raise ValueError(f"no {kind} device matching {name!r}; available: {names}")


def resample(audio: np.ndarray, sr_from: int, sr_to: int) -> np.ndarray:
    if sr_from == sr_to:
        return audio.astype(np.float32)
    idx = np.linspace(0, len(audio) - 1, int(round(len(audio) * sr_to / sr_from)))
    return np.interp(idx, np.arange(len(audio)), audio).astype(np.float32)


class MicStream:
    """Captures from an input device, yields 16 kHz mono float32 frames."""

    def __init__(self, device: str | None = None, frame: int = 480, sr: int = 16000):
        import sounddevice as sd
        self.sr, self.frame = sr, frame
        self.q: queue.Queue[np.ndarray] = queue.Queue(maxsize=500)
        idx = find_device(device, "input")
        self.stream = sd.InputStream(device=idx, channels=1, samplerate=sr, blocksize=frame, dtype="float32",
                                     callback=lambda data, *_: self.q.put_nowait(data[:, 0].copy())
                                     if not self.q.full() else None)

    def start(self) -> None:
        self.stream.start()

    def stop(self) -> None:
        self.stream.stop()
        self.stream.close()

    def frames(self, timeout: float = 0.5) -> Iterator[np.ndarray | None]:
        while True:
            try:
                yield self.q.get(timeout=timeout)
            except queue.Empty:
                yield None


class ArraySource:
    """Plays a numpy buffer as if it came from a microphone (tests / replaying recordings)."""

    def __init__(self, audio: np.ndarray, frame: int = 480, sr: int = 16000):
        self.audio, self.frame, self.sr = audio.astype(np.float32), frame, sr

    def start(self) -> None: ...

    def stop(self) -> None: ...

    def frames(self, timeout: float = 0.5) -> Iterator[np.ndarray | None]:
        for i in range(0, len(self.audio) - self.frame + 1, self.frame):
            yield self.audio[i:i + self.frame]
        while True:
            yield None


class Speaker:
    """Plays audio to an output device, e.g. "CABLE Input" which VRChat uses as its microphone."""

    def __init__(self, device: str | None = None):
        self.device = find_device(device, "output")

    def play(self, audio: np.ndarray, sr: int) -> None:
        import sounddevice as sd
        sd.play(audio, sr, device=self.device, blocking=True)
