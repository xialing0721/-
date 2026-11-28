"""Smooths noisy, slow (2-5 Hz) OCR detections into a stable entity list.

* EMA on distance / bearing
* dead-reckoning: between OCR frames, our own turning shifts every bearing
* entities that are not seen for `forget_after` seconds are dropped
"""
from __future__ import annotations

from dataclasses import dataclass

from ..blackboard import Entity


@dataclass
class _Track:
    name: str
    distance: float
    bearing: float
    last_seen: float
    hits: int = 1


def _wrap(a: float) -> float:
    return (a + 180) % 360 - 180


class EntityTracker:
    def __init__(self, alpha: float = 0.5, forget_after: float = 3.0, min_hits: int = 1):
        self.alpha, self.forget_after, self.min_hits = alpha, forget_after, min_hits
        self.tracks: dict[str, _Track] = {}

    def observe(self, detections: list[dict], now: float) -> None:
        a = self.alpha
        for d in detections:
            t = self.tracks.get(d["name"])
            if t is None:
                self.tracks[d["name"]] = _Track(d["name"], d["distance"], d["bearing"], now)
            else:
                t.distance = a * d["distance"] + (1 - a) * t.distance
                t.bearing = _wrap(t.bearing + a * _wrap(d["bearing"] - t.bearing))
                t.last_seen, t.hits = now, t.hits + 1

    def rotate(self, degrees: float) -> None:
        """We turned right by *degrees*: everything else appears further left."""
        for t in self.tracks.values():
            t.bearing = _wrap(t.bearing - degrees)

    def entities(self, now: float, tags_for=lambda name: set()) -> list[Entity]:
        for k in [k for k, t in self.tracks.items() if now - t.last_seen > self.forget_after]:
            del self.tracks[k]
        return [Entity(t.name, t.distance, t.bearing, {"player"} | tags_for(t.name))
                for t in self.tracks.values() if t.hits >= self.min_hits]
