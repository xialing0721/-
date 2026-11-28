"""Perception layer. Everything the AI knows about the world ends up on the Blackboard.

Real implementations (screen capture + OCR/YOLO, faster-whisper STT) plug in by
subclassing Perception. MockPerception simulates a small world for offline runs.
"""
from __future__ import annotations

import math
import random

from .blackboard import Blackboard, Entity


class Perception:
    last_action = None          # set by the Agent every control tick

    def on_osc(self, bb: Blackboard, addr: str, value) -> None:
        """Map VRChat OSC avatar parameters onto the blackboard."""
        name = addr.rsplit("/", 1)[-1]
        bb.osc_params[name] = value
        if name in ("VelocityX", "VelocityZ"):
            vx = float(bb.osc_params.get("VelocityX", 0) or 0)
            vz = float(bb.osc_params.get("VelocityZ", 0) or 0)
            bb.speed = math.hypot(vx, vz)
            bb.speed_known = True
        elif name == "Grounded":
            bb.grounded = bool(value)
        elif name == "AI_Enabled":
            bb.ai_enabled = bool(value)

    def update(self, bb: Blackboard, dt: float) -> None:
        """Override: screen capture / OCR / STT."""


class MockPerception(Perception):
    """A tiny 2D simulation: the AI and a few players walk around a 40x40 field."""

    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)
        self.x, self.y, self.heading = 0.0, 0.0, 0.0
        self.players = {f"player{i}": [self.rng.uniform(-15, 15), self.rng.uniform(-15, 15)] for i in range(3)}

    def update(self, bb: Blackboard, dt: float) -> None:
        a = self.last_action
        if a:
            self.heading = (self.heading + a.turn * 120 * dt) % 360
            spd = a.forward * (4.0 if a.run else 2.0)
            nx = self.x + math.sin(math.radians(self.heading)) * spd * dt
            ny = self.y + math.cos(math.radians(self.heading)) * spd * dt
            blocked = abs(nx) > 20 or abs(ny) > 20
            if not blocked:
                self.x, self.y = nx, ny
            bb.speed = 0.0 if blocked else abs(spd)
            bb.speed_known = True
        for p in self.players.values():
            p[0] = max(-20, min(20, p[0] + self.rng.uniform(-1, 1) * dt))
            p[1] = max(-20, min(20, p[1] + self.rng.uniform(-1, 1) * dt))
        bb.entities = []
        for name, (px, py) in self.players.items():
            dx, dy = px - self.x, py - self.y
            ang = math.degrees(math.atan2(dx, dy)) - self.heading
            ang = (ang + 180) % 360 - 180
            tags = {"player"} | ({"tagger"} if name == bb.game_state.get("tagger") else set())
            bb.entities.append(Entity(name, math.hypot(dx, dy), ang, tags))


class ScreenPerception(Perception):
    """Real perception: capture the VRChat window, OCR nameplates + HUD text in a background thread.

    OCR runs at a few Hz; between frames the tracker dead-reckons bearings from our own turn input.
    """

    def __init__(self, capture=None, ocr=None, cfg=None, turn_rate_dps: float = 90.0,
                 ocr_period: float = 0.4, clock=None):
        import threading
        import time

        from .vision import EntityTracker, NameplateConfig
        self.capture, self.ocr = capture, ocr
        self.cfg = cfg or NameplateConfig()
        self.turn_rate_dps = turn_rate_dps
        self.ocr_period = ocr_period
        self.tracker = EntityTracker()
        self.yaw_source = None          # VR body: callable -> world yaw of the view (deg)
        self._last_yaw = None
        self.clock = clock or time.monotonic
        self._lock = threading.Lock()
        self._pending: tuple[list, str] | None = None
        self._stop = threading.Event()
        self._thread = None
        self.frames = 0

    # --- background OCR ---
    def process_frame(self, img) -> tuple[list[dict], str]:
        from .vision import nameplates_to_entities
        h, w = img.shape[:2]
        boxes = self.ocr.read(img)
        dets = nameplates_to_entities(boxes, w, h, self.cfg)
        names = {d["name"] for d in dets}
        from .vision.nameplates import clean_name
        hud = " ".join(b.text for b in boxes if clean_name(b.text) not in names)
        return dets, hud

    def _worker(self) -> None:
        import logging
        import time
        log = logging.getLogger(__name__)
        while not self._stop.is_set():
            t0 = time.monotonic()
            try:
                result = self.process_frame(self.capture.grab())
                with self._lock:
                    self._pending = result
                self.frames += 1
            except Exception as e:     # never kill perception on one bad frame
                log.warning("vision frame failed: %s", e)
            self._stop.wait(max(0.0, self.ocr_period - (time.monotonic() - t0)))

    def start(self) -> None:
        import threading
        if self._thread is None and self.capture and self.ocr:
            self._thread = threading.Thread(target=self._worker, daemon=True, name="vision")
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    # --- control-loop side (fast, no OCR here) ---
    def update(self, bb: Blackboard, dt: float) -> None:
        if self.yaw_source is not None:
            yaw = self.yaw_source()
            if self._last_yaw is not None:
                self.tracker.rotate((yaw - self._last_yaw + 180) % 360 - 180)
            self._last_yaw = yaw
        elif self.last_action is not None and self.last_action.turn:
            self.tracker.rotate(self.last_action.turn * self.turn_rate_dps * dt)
        with self._lock:
            pending, self._pending = self._pending, None
        now = self.clock()
        if pending is not None:
            dets, hud = pending
            self.tracker.observe(dets, now)
            bb.screen_text = hud[:500]
        from .vision.nameplates import clean_name
        tagger = clean_name(bb.game_state.get("tagger") or "") or None
        bb.entities = self.tracker.entities(now, lambda n: {"tagger"} if n == tagger else set())
