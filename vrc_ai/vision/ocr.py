"""OCR backends. Anything returning list[TextBox] works (PaddleOCR, Windows OCR, a VLM...)."""
from __future__ import annotations

from typing import Protocol

from .nameplates import TextBox


class OcrBackend(Protocol):
    def read(self, img) -> list[TextBox]: ...


class RapidOcrBackend:
    """rapidocr-onnxruntime: CPU, Chinese + English, models bundled in the wheel."""

    def __init__(self):
        from rapidocr_onnxruntime import RapidOCR
        self._ocr = RapidOCR()

    def read(self, img) -> list[TextBox]:
        result, _ = self._ocr(img)
        boxes = []
        for pts, text, score in result or []:
            xs, ys = [p[0] for p in pts], [p[1] for p in pts]
            boxes.append(TextBox(text, min(xs), min(ys), max(xs), max(ys), float(score)))
        return boxes
