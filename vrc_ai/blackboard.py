"""Shared world state. Every layer reads/writes here; nothing talks to each other directly."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Entity:
    name: str
    distance: float            # metres
    bearing: float             # degrees, -180..180, 0 = straight ahead, + = right
    tags: set[str] = field(default_factory=set)


@dataclass
class Blackboard:
    world: str = ""
    speed: float = 0.0                       # from OSC VelocityX/Z
    speed_known: bool = False                # only run anti-stuck once we actually receive velocity
    grounded: bool = True
    entities: list[Entity] = field(default_factory=list)
    heard: list[tuple[str, str]] = field(default_factory=list)   # (speaker, text) pending
    screen_text: str = ""
    game_state: dict[str, Any] = field(default_factory=dict)     # plugin-specific
    ai_enabled: bool = True
    osc_params: dict[str, Any] = field(default_factory=dict)
    events: list[str] = field(default_factory=list)              # notable changes -> trigger LLM
    updated: float = field(default_factory=time.monotonic)

    def nearest(self, tag: str | None = None) -> Entity | None:
        cands = [e for e in self.entities if tag is None or tag in e.tags]
        return min(cands, key=lambda e: e.distance, default=None)

    def push_event(self, ev: str) -> None:
        self.events.append(ev)
        del self.events[:-20]

    def pop_events(self) -> list[str]:
        ev, self.events = self.events, []
        return ev
