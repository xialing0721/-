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


_DLL_DIRS_ADDED = False


def add_nvidia_dll_dirs() -> None:
    """Windows: the pip wheels nvidia-cublas-cu12 / nvidia-cudnn-cu12 put their DLLs in site-packages/nvidia/*/bin,
    which is not on the DLL search path. Add them so CTranslate2 can find cublas64_12.dll / cudnn64_9.dll."""
    global _DLL_DIRS_ADDED
    import os
    import sys
    if _DLL_DIRS_ADDED or sys.platform != "win32":
        return
    _DLL_DIRS_ADDED = True
    import glob
    import site
    roots = site.getsitepackages() + [site.getusersitepackages()]
    for root in roots:
        for d in glob.glob(os.path.join(root, "nvidia", "*", "bin")):
            try:
                os.add_dll_directory(d)
            except OSError:
                continue
            os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")


def cuda_runtime_ok() -> bool:
    """faster-whisper's "auto" picks CUDA whenever an NVIDIA GPU exists, but then needs the CUDA 12
    cuBLAS/cuDNN DLLs at the first decode. Check up front so we can choose CPU cleanly."""
    add_nvidia_dll_dirs()
    try:
        import ctranslate2
        if ctranslate2.get_cuda_device_count() == 0:
            return False
    except Exception:
        return False
    import sys
    if sys.platform != "win32":
        return True
    import ctypes
    try:
        ctypes.WinDLL("cublas64_12.dll")
        ctypes.WinDLL("cudnn64_9.dll")
        return True
    except OSError:
        return False



PROMPTS = {
    # Whisper tends to output Traditional Chinese; a Simplified prompt steers it (and adds punctuation).
    "zh": "以下是普通话的句子，我们在VRChat里聊天，可能会问到你是不是AI。",
    "en": "We're hanging out and chatting in VRChat. Someone might ask if you're an AI.",
    "ja": "VRChatで雑談しています。",
}
AUTO_LANGS = ("zh", "en", "ja", "ko")


class WhisperStt:
    """faster-whisper on CPU (int8) or GPU. Model is downloaded on first use.

    language: "zh" / "en" / ... fixed, or "auto" (or None / "") = detect per utterance among AUTO_LANGS;
    when detection is unsure, keep the previous utterance's language (default `fallback`).
    The language of the last utterance is in `last_language` (used to answer in the same language).
    """

    def __init__(self, model: str = "small", language: str | None = "zh", device: str = "auto",
                 fallback: str = "zh", min_prob: float = 0.5):
        from faster_whisper import WhisperModel
        if device == "auto":
            device = "cuda" if cuda_runtime_ok() else "cpu"
        compute = "int8" if device == "cpu" else "float16"
        self.device = device
        self.model_name = model
        self.model = WhisperModel(model, device=device, compute_type=compute)
        self.auto = not language or language == "auto"
        self.language = None if self.auto else language
        self.fallback, self.min_prob = fallback, min_prob
        self.last_language = self.language or fallback
        self.prompt = PROMPTS.get(self.language) if self.language else None

    def warmup(self) -> None:
        """The first GPU decode takes ~5 s (kernel load); do it at startup, not on the first sentence."""
        try:
            self._run(np.zeros(16000, np.float32), self.last_language)
        except RuntimeError:
            pass

    def detect(self, audio: np.ndarray) -> str:
        """Most likely of AUTO_LANGS; unsure -> stay with the previous language."""
        _, _, probs = self.model.detect_language(audio)
        best = max((p for p in probs if p[0] in AUTO_LANGS), key=lambda p: p[1], default=None)
        if best is None or best[1] < self.min_prob:
            return self.last_language
        return best[0]

    def _run(self, audio: np.ndarray, language: str | None):
        segs, _ = self.model.transcribe(audio, language=language, beam_size=1,
                                        condition_on_previous_text=False, vad_filter=False,
                                        initial_prompt=PROMPTS.get(language) if self.auto else self.prompt)
        return list(segs)                              # generator: decoding (and CUDA loading) happens here

    def _transcribe(self, audio: np.ndarray):
        lang = self.detect(audio) if self.auto else self.language
        return self._run(audio, lang), lang

    def transcribe(self, audio: np.ndarray, sr: int = 16000) -> str | None:
        if sr != 16000:
            idx = np.linspace(0, len(audio) - 1, int(len(audio) * 16000 / sr))
            audio = np.interp(idx, np.arange(len(audio)), audio)
        audio = audio.astype(np.float32)
        try:
            segs, lang = self._transcribe(audio)
        except RuntimeError as e:
            # "auto" picks the GPU when an NVIDIA card is present, but the CUDA 12 runtime (cublas/cudnn DLLs)
            # is often not installed: fall back to CPU once instead of failing every utterance.
            if not any(k in str(e).lower() for k in ("cublas", "cudnn", "cuda")):
                raise
            import gc
            from faster_whisper import WhisperModel
            self.model = None
            gc.collect()
            self.device = "cpu"
            self.model = WhisperModel(self.model_name, device="cpu", compute_type="int8")
            segs, lang = self._transcribe(audio)
        segs = [s for s in segs if s.no_speech_prob < 0.6 and s.avg_logprob > -1.2]
        text = clean_transcript("".join(s.text for s in segs))
        if text and lang:
            self.last_language = lang
        return text