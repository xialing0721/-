"""Speech-to-text backends."""
from __future__ import annotations

import re
from typing import Protocol

import numpy as np

# Whisper is known to hallucinate these on silence / music, especially in Chinese.
HALLUCINATIONS = re.compile(
    r"(字幕|订阅|點贊|点赞|谢谢观看|謝謝觀看|感谢观看|明镜|請不吝|请不吝|amara\.org|thanks for watching|"
    r"subscribe|♪|\[music\]|\(music\))", re.I)


def clean_transcript(text: str) -> str | None:
    text = " ".join(text.split()).strip()
    if len(re.sub(r"\W", "", text)) < 2 or HALLUCINATIONS.search(text):
        return None
    return text


class SttBackend(Protocol):
    def transcribe(self, audio: np.ndarray, sr: int = 16000) -> str | None: ...


class WhisperStt:
    """faster-whisper on CPU (int8) or GPU. Model is downloaded on first use."""

    def __init__(self, model: str = "small", language: str | None = "zh", device: str = "auto"):
        from faster_whisper import WhisperModel
        compute = "int8" if device in ("cpu", "auto") else "float16"
        self.model = WhisperModel(model, device=device, compute_type=compute)
        self.language = language or None
        # Whisper tends to output Traditional Chinese; a Simplified prompt steers it (and adds punctuation).
        self.prompt = "以下是普通话的句子，我们在VRChat里聊天。" if self.language == "zh" else None

    def transcribe(self, audio: np.ndarray, sr: int = 16000) -> str | None:
        if sr != 16000:
            idx = np.linspace(0, len(audio) - 1, int(len(audio) * 16000 / sr))
            audio = np.interp(idx, np.arange(len(audio)), audio)
        segs, _ = self.model.transcribe(audio.astype(np.float32), language=self.language, beam_size=1,
                                        condition_on_previous_text=False, vad_filter=False,
                                        initial_prompt=self.prompt)
        segs = [s for s in segs if s.no_speech_prob < 0.6 and s.avg_logprob > -1.2]
        return clean_transcript("".join(s.text for s in segs))
