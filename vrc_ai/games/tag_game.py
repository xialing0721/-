"""Example game: tag (鬼抓人). Fully playable without the LLM."""
from __future__ import annotations

import re

from ..intent import Action, Intent
from .base import GamePlugin, go_away, go_towards


class TagGame(GamePlugin):
    name = "tag"
    rules = ("鬼抓人：被标记为 tagger 的玩家是鬼。如果我是鬼(i_am_tagger=true)，就追最近的玩家；"
             "否则远离鬼，鬼很远时可以找掩体躲起来或闲逛。")
    intents = {
        "chase": "追逐某个玩家，args: {\"target\": 名字}，不填则追最近的",
        "flee": "远离鬼，全速跑",
        "hide": "停下不动，降低存在感",
        "wander": "闲逛",
    }
    default_intent = "wander"

    # HUD banners from tag worlds (extend per world). Group 1 = tagger name where applicable.
    YOU_ARE_IT = re.compile(r"(you(?:'re| are) it|你是鬼|你成为了鬼)", re.I)
    TAGGER_IS = re.compile(r"(?:^|\s)([\w\u4e00-\u9fff\-.]{2,24})\s*(?:is it|is the tagger|是鬼|成为了鬼)", re.I)
    NOT_IT = re.compile(r"(you(?:'re| are) safe|not it|你不是鬼|逃跑)", re.I)
    GAME_ON = re.compile(r"(tag|鬼抓人|捉迷藏)", re.I)

    def update_state(self, bb) -> None:
        text = bb.screen_text
        if not text:
            return
        gs = bb.game_state
        if self.GAME_ON.search(text):
            gs["tag_active"] = True
        if self.YOU_ARE_IT.search(text):
            if not gs.get("i_am_tagger"):
                bb.push_event("became_tagger")
            gs["i_am_tagger"], gs["tag_active"] = True, True
            gs.pop("tagger", None)
            return
        m = self.TAGGER_IS.search(text)
        if m and m.group(1).lower() != "you":
            if gs.get("tagger") != m.group(1):
                bb.push_event(f"tagger_is:{m.group(1)}")
            gs["tagger"], gs["i_am_tagger"], gs["tag_active"] = m.group(1), False, True
        elif self.NOT_IT.search(text) and gs.get("i_am_tagger"):
            gs["i_am_tagger"] = False
            bb.push_event("no_longer_tagger")

    def detect(self, bb) -> bool:
        return bool(bb.game_state.get("tag_active")) or "tag" in bb.world.lower() or "鬼抓人" in bb.world

    def summarize(self, bb) -> dict:
        s = super().summarize(bb)
        s["i_am_tagger"] = bool(bb.game_state.get("i_am_tagger"))
        t = bb.nearest("tagger")
        s["tagger_dist"] = round(t.distance, 1) if t else None
        return s

    def fallback_intent(self, bb) -> Intent:
        if bb.game_state.get("i_am_tagger"):
            p = bb.nearest("player")
            return Intent("chase", {"target": p.name} if p else {})
        t = bb.nearest("tagger")
        if t and t.distance < 10:
            return Intent("flee")
        if t and t.distance < 18:
            return Intent("hide")
        return Intent("wander")

    def tick(self, bb, intent: Intent, dt: float) -> Action:
        if intent.name == "chase":
            name = intent.args.get("target")
            t = next((e for e in bb.entities if e.name == name), None) or bb.nearest("player")
            return go_towards(t.bearing, run=True) if t else Action(turn=0.5)
        if intent.name == "flee":
            t = bb.nearest("tagger")
            if t is None or t.distance > 15:
                intent.args["_done"] = True
                return Action(forward=0.5)
            return go_away(t.bearing, run=True)
        if intent.name == "hide":
            t = bb.nearest("tagger")
            if t and t.distance < 8:            # local safety: don't hide while the tagger is on top of us
                return go_away(t.bearing, run=True)
            return Action.stop()
        return Action(forward=0.6, turn=0.2)
