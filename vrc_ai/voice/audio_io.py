"""Audio devices (sounddevice / PortAudio). Kept tiny so tests can swap in fakes."""
from __future__ import annotations

import queue
from typing import Iterator

import numpy as np


LOOPBACK_PREFIX = "loopback:"


def is_loopback(name: str | None) -> bool:
    return bool(name) and name.lower().startswith(LOOPBACK_PREFIX)


def find_loopback(name: str) -> dict:
    """WASAPI loopback of an output device (Windows, needs PyAudioWPatch). "loopback:" alone = default output."""
    import pyaudiowpatch as pa
    want = name[len(LOOPBACK_PREFIX):].strip().lower()
    p = pa.PyAudio()
    try:
        devs = list(p.get_loopback_device_info_generator())
        if not want:
            spk = p.get_device_info_by_index(p.get_host_api_info_by_type(pa.paWASAPI)["defaultOutputDevice"])
            want = spk["name"].lower()
        for d in devs:
            if want in d["name"].lower():
                return d
    finally:
        p.terminate()
    raise ValueError(f"no loopback device matching {name!r}; available: {[d['name'] for d in devs]}")


def find_device(name: str | None, kind: str = "input", devices=None) -> int | None:
    """Pick a device by (case-insensitive) substring, e.g. "CABLE-B Output". None = system default.
    For input, "loopback:<output name>" records what that output device is playing (see LoopbackStream)."""
    if not name:
        return None
    if kind == "input" and is_loopback(name):
        return int(find_loopback(name)["index"])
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


class LoopbackStream:
    """Records what an output device plays (WASAPI loopback via PyAudioWPatch); yields 16 kHz mono frames.
    Lets the AI hear VRChat through the user's own headphones without a second virtual cable."""

    loopback = True         # the AI's own voice goes to VRChat's mic, not these headphones: can listen while talking

    def __init__(self, device: str, frame: int = 480, sr: int = 16000):
        self.sr, self.frame = sr, frame
        self.q: queue.Queue[np.ndarray] = queue.Queue(maxsize=500)
        info = find_loopback(device)
        self.src_sr = int(info["defaultSampleRate"])
        self.ch = int(info["maxInputChannels"]) or 2
        self._buf = np.zeros(0, np.float32)
        self._index = int(info["index"])
        self._pa = None
        self.stream = None          # opened in start(): WASAPI wants open + start on the same (listening) thread

    def _cb(self, data, n, _time, _status):
        import pyaudiowpatch as pa
        a = np.frombuffer(data, np.float32).reshape(-1, self.ch).mean(axis=1)
        self._buf = np.concatenate([self._buf, resample(a, self.src_sr, self.sr)])
        while len(self._buf) >= self.frame:
            f, self._buf = self._buf[:self.frame], self._buf[self.frame:]
            if not self.q.full():
                self.q.put_nowait(f.copy())
        return None, pa.paContinue

    def start(self) -> None:
        import pyaudiowpatch as pa
        self._pa = pa.PyAudio()
        self.stream = self._pa.open(format=pa.paFloat32, channels=self.ch, rate=self.src_sr, input=True,
                                    input_device_index=self._index, frames_per_buffer=1024,
                                    stream_callback=self._cb)

    def stop(self) -> None:
        if self.stream is not None:
            self.stream.stop_stream()
            self.stream.close()
            self.stream = None
        if self._pa is not None:
            self._pa.terminate()
            self._pa = None

    def frames(self, timeout: float = 0.5) -> Iterator[np.ndarray | None]:
        while True:
            try:
                yield self.q.get(timeout=timeout)
            except queue.Empty:
                yield None


class MicStream:
    """Captures from an input device, yields 16 kHz mono float32 frames."""

    def __new__(cls, device: str | None = None, *a, **kw):
        if is_loopback(device):
            return LoopbackStream(device, *a, **kw)
        return super().__new__(cls)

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

    def stop(self) -> None:
        """Cut the current sentence short (called from another thread when someone talks over us)."""
        import sounddevice as sd
        sd.stop()
