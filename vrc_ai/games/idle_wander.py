"""Default behaviour when no game is detected: wander around and socialise."""
from __future__ import annotations

import random

from ..intent import Action, Intent
from .base import GamePlugin, go_towards


class IdleWander(GamePlugin):
    name = "idle_wander"
    rules = "没有在玩特定游戏。可以四处走走，看到玩家可以靠近打招呼，别贴太近（保持2米以上）。"
    intents = {
        "wander": "随机漫步",
        "approach": "走向某个玩家，args: {\"target\": 名字}",
        "wave": "原地挥手/做表情",
        "dance": "原地跳舞（气氛好、有人邀请时）",
        "clap": "鼓掌",
        "idle": "站着不动",
    }
    default_intent = "wander"

    def __init__(self, seed: int | None = None):
        self.rng = random.Random(seed)
        self._wander_turn = 0.0
        self._wander_timer = 0.0

    def detect(self, bb) -> bool:
        return True

    def fallback_intent(self, bb) -> Intent:
        p = bb.nearest("player")
        if p and 2.5 < p.distance < 8 and self.rng.random() < 0.5:
            return Intent("approach", {"target": p.name})
        return Intent("wander")

    def tick(self, bb, intent: Intent, dt: float) -> Action:
        if intent.name == "approach":
            t = next((e for e in bb.entities if e.name == intent.args.get("target")), None)
            if t is None:
                intent.args["_done"] = True
                return Action.stop()
            if t.distance < 2.0:
                intent.args["_done"] = True
                return Action(turn=t.bearing / 45, emote=1, gesture="wave")
            return go_towards(t.bearing)
        if intent.name == "wave":
            return Action(emote=1, gesture="wave")
        if intent.name in ("dance", "clap"):
            return Action(gesture=intent.name)
        if intent.name == "idle":
            return Action.stop()
        # wander
        self._wander_timer -= dt
        if self._wander_timer <= 0:
            self._wander_turn = self.rng.uniform(-0.6, 0.6)
            self._wander_timer = self.rng.uniform(1.5, 4.0)
        return Action(forward=0.7, turn=self._wander_turn)
