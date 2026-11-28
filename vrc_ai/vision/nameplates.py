"""Turn OCR text boxes into players: nameplates float above heads, so
  horizontal position -> bearing,  nameplate height on screen -> distance."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field


@dataclass
class TextBox:
    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    score: float = 1.0

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2

    @property
    def h(self) -> float:
        return self.y1 - self.y0


@dataclass
class NameplateConfig:
    hfov_deg: float = 90.0              # VRChat desktop default horizontal FOV-ish; calibrate
    # distance = ref_height_px_at_1m * (screen_h / ref_screen_h) / box_height_px
    ref_height_px_at_1m: float = 60.0
    ref_screen_h: int = 1080
    min_score: float = 0.6
    min_len: int = 2
    region: tuple[float, float, float, float] = (0.0, 0.05, 1.0, 0.85)   # x0,y0,x1,y1 fractions; skip HUD edges
    ignore: set[str] = field(default_factory=lambda: {
        "vrchat", "mute", "muted", "menu", "options", "quick menu", "safe mode", "osc"})
    self_name: str = ""                  # never report ourselves


_CLEAN = re.compile(r"[^\w\u3040-\u30ff\u4e00-\u9fff\-.']+")


def clean_name(text: str) -> str:
    """Canonical player name. OCR spacing is unreliable ("Bob The Builder" vs "BobTheBuilder"),
    so whitespace and punctuation noise are dropped; use this for every name comparison."""
    return _CLEAN.sub("", text)


def bearing_from_x(cx: float, width: float, hfov_deg: float) -> float:
    """Pinhole projection: pixel column -> degrees from screen centre (+ = right)."""
    half = math.radians(hfov_deg) / 2
    nx = (cx / width) * 2 - 1                         # -1..1
    return math.degrees(math.atan(nx * math.tan(half)))


def distance_from_height(h: float, screen_h: int, cfg: NameplateConfig) -> float:
    ref = cfg.ref_height_px_at_1m * screen_h / cfg.ref_screen_h
    return max(0.3, ref / max(h, 1.0))


def nameplates_to_entities(boxes: list[TextBox], width: int, height: int,
                           cfg: NameplateConfig | None = None) -> list[dict]:
    """Return [{name, distance, bearing}] — plain dicts so the tracker can smooth them."""
    cfg = cfg or NameplateConfig()
    rx0, ry0, rx1, ry1 = cfg.region
    out: dict[str, dict] = {}
    for b in boxes:
        if b.score < cfg.min_score:
            continue
        if not (rx0 * width <= b.cx <= rx1 * width and ry0 * height <= (b.y0 + b.y1) / 2 <= ry1 * height):
            continue
        name = clean_name(b.text)
        if (len(name) < cfg.min_len or name.lower() in cfg.ignore
                or name.lower() in {clean_name(i).lower() for i in cfg.ignore}
                or name == clean_name(cfg.self_name)):
            continue
        d = {"name": name,
             "distance": distance_from_height(b.h, height, cfg),
             "bearing": bearing_from_x(b.cx, width, cfg.hfov_deg),
             "score": b.score}
        if name not in out or out[name]["score"] < b.score:   # duplicate reads: keep best
            out[name] = d
    return list(out.values())
