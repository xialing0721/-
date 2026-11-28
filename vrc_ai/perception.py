"""Perception layer. Everything the AI knows about the world ends up on the Blackboard.

Real implementations (screen capture + OCR/YOLO, faster-whisper STT) plug in by
subclassing Perception. MockPerception simulates a small world for offline runs.
"""
from __future__ import annotations

import math
import random

from .blackboard import Blackboard, Entity


class Perception:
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
        self.last_action = None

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
