"""Intent (high-level goal from strategy layer) and Action (per-tick control)."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Intent:
    name: str
    args: dict[str, Any] = field(default_factory=dict)
    say: str | None = None
    reason: str = ""
    source: str = "local"          # "llm" | "local"
    created: float = field(default_factory=time.monotonic)

    def age(self) -> float:
        return time.monotonic() - self.created


@dataclass
class Action:
    """One tick of control input. Axes are -1..1."""
    forward: float = 0.0       # /input/Vertical
    strafe: float = 0.0        # /input/Horizontal
    turn: float = 0.0          # /input/LookHorizontal
    jump: bool = False
    run: bool = False
    emote: int | None = None   # /avatar/parameters/Emote

    def clamp(self) -> "Action":
        c = lambda v: max(-1.0, min(1.0, float(v)))
        return Action(c(self.forward), c(self.strafe), c(self.turn), bool(self.jump), bool(self.run), self.emote)

    @staticmethod
    def stop() -> "Action":
        return Action()


def parse_intent(data: Any, allowed: dict[str, str], default: str) -> Intent:
    """Validate an LLM JSON reply. Unknown intents fall back to *default*."""
    if not isinstance(data, dict):
        return Intent(default, reason="invalid reply")
    name = data.get("intent")
    args = data.get("args") if isinstance(data.get("args"), dict) else {}
    say = data.get("say")
    say = say.strip()[:300] if isinstance(say, str) and say.strip() else None
    reason = str(data.get("reason", ""))[:200]
    if name not in allowed:
        return Intent(default, say=say, reason=f"unknown intent {name!r}")
    return Intent(name, args, say, reason, source="llm")
