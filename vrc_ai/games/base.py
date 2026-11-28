"""GamePlugin: one class per game. A plugin can play the game on its own; the LLM is an optional coach."""
from __future__ import annotations

from ..blackboard import Blackboard
from ..intent import Action, Intent


def steer(bearing: float, gain: float = 1 / 45) -> float:
    """Turn input that rotates towards *bearing* (degrees)."""
    return max(-1.0, min(1.0, bearing * gain))


def go_towards(bearing: float, run: bool = False) -> Action:
    fwd = 1.0 if abs(bearing) < 60 else 0.2
    return Action(forward=fwd, turn=steer(bearing), run=run)


def go_away(bearing: float, run: bool = True) -> Action:
    away = bearing + 180 if bearing < 0 else bearing - 180
    return go_towards(away, run=run)


class GamePlugin:
    name = "base"
    rules = ""
    intents: dict[str, str] = {}
    default_intent = "idle"

    def detect(self, bb: Blackboard) -> bool:
        return False

    def update_state(self, bb: Blackboard) -> None:
        """Parse bb.screen_text / osc_params into bb.game_state (e.g. "you are IT" banners)."""

    def summarize(self, bb: Blackboard) -> dict:
        return {"nearby": [{"name": e.name, "dist": round(e.distance, 1), "dir": round(e.bearing),
                            "tags": sorted(e.tags)} for e in sorted(bb.entities, key=lambda e: e.distance)[:5]],
                "screen_text": bb.screen_text[:200]}

    def fallback_intent(self, bb: Blackboard) -> Intent:
        return Intent(self.default_intent)

    def tick(self, bb: Blackboard, intent: Intent, dt: float) -> Action:
        return Action.stop()
