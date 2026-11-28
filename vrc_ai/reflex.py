"""Reflex layer: fast, rule-based overrides (anti-stuck). Never calls the LLM."""
from __future__ import annotations

import random
import time

from .blackboard import Blackboard
from .intent import Action


class Reflex:
    def __init__(self, stuck_after: float = 2.0, recover_for: float = 0.8):
        self.stuck_after, self.recover_for = stuck_after, recover_for
        self._stuck_since: float | None = None
        self._recover_until = 0.0
        self._recover_action = Action.stop()

    def check(self, bb: Blackboard, commanded: Action, now: float | None = None) -> Action | None:
        """Return an overriding Action, or None to let tactics run."""
        now = time.monotonic() if now is None else now
        if not bb.ai_enabled:
            return Action.stop()
        if now < self._recover_until:
            return self._recover_action
        wants_move = abs(commanded.forward) > 0.3
        if wants_move and bb.speed_known and bb.speed < 0.05:
            if self._stuck_since is None:
                self._stuck_since = now
            if now - self._stuck_since > self.stuck_after:
                self._stuck_since = None
                self._recover_until = now + self.recover_for
                self._recover_action = Action(forward=-1.0, turn=random.choice([-1.0, 1.0]), jump=True)
                bb.push_event("stuck")
                return self._recover_action
        else:
            self._stuck_since = None
        return None
