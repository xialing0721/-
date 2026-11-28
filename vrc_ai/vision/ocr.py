"""OCR backends. Anything returning list[TextBox] works (PaddleOCR, Windows OCR, a VLM...)."""
from __future__ import annotations

from typing import Protocol

from .nameplates import TextBox


class OcrBackend(Protocol):
    def read(self, img) -> list[TextBox]: ...


def _has_directml() -> bool:
    try:
        import onnxruntime
        return "DmlExecutionProvider" in onnxruntime.get_available_providers()
    except Exception:
        return False


class RapidOcrBackend:
    """rapidocr-onnxruntime: Chinese + English, models bundled in the wheel.
    Uses the GPU through DirectML when onnxruntime-directml is installed (Windows: ~0.2 s/frame vs ~2 s on CPU)."""

    def __init__(self, gpu: bool | None = None):
        from rapidocr_onnxruntime import RapidOCR
        # Nameplates are upright: skip the 180° classifier. Detect at the frame's own size (the default
        # upscales the short side to 736 px, which is slow and does not help for 1280-wide frames).
        kw = dict(use_cls=False, det_limit_type="max", det_limit_side_len=1280)
        self.gpu = _has_directml() if gpu is None else gpu
        if self.gpu:
            kw.update(det_use_dml=True, rec_use_dml=True)
        try:
            self._ocr = RapidOCR(**kw)
        except Exception:
            if not self.gpu:
                raise
            self.gpu = False
            self._ocr = RapidOCR(use_cls=False, det_limit_type="max", det_limit_side_len=1280)

    def read(self, img) -> list[TextBox]:
        result, _ = self._ocr(img)
        boxes = []
        for pts, text, score in result or []:
            xs, ys = [p[0] for p in pts], [p[1] for p in pts]
            boxes.append(TextBox(text, min(xs), min(ys), max(xs), max(ys), float(score)))
        return boxes
