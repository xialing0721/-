"""Strategy layer: asks DeepSeek for a high-level intent; falls back to the plugin's own logic."""
from __future__ import annotations

import json
import logging
import time

from .blackboard import Blackboard
from .deepseek import DeepSeekClient, LLMError
from .games.base import GamePlugin
from .intent import Intent, parse_intent

log = logging.getLogger(__name__)

SYSTEM = """你是 VRChat 里一个 AI 玩家的"战略大脑"。你只负责决定高层意图，具体操作由本地程序完成。
当前游戏：{game}
游戏规则/说明：{rules}
可选意图（只能从中选择一个）：
{intents}
严格输出 JSON：{{"intent": "<意图名>", "args": {{}}, "say": "<可选，想在聊天框说的话，<=40字，没有就留空>", "gesture": "<可选肢体动作: wave/nod/shake/point/clap/thumbs_up/dance，没有就留空>", "reason": "<简短理由>"}}
只在有理由时才说话或做动作，不要每次都说。"""


class Strategist:
    def __init__(self, llm: DeepSeekClient, min_period: float = 2.0, max_period: float = 10.0):
        self.llm, self.min_period, self.max_period = llm, min_period, max_period
        self._last = -1e9
        self._busy = False

    def should_think(self, bb: Blackboard, current: Intent, now: float) -> bool:
        if self._busy or now - self._last < self.min_period:
            return False
        # Someone talking is the conversation layer's job: "heard_voice" alone does not trigger a (costly) re-plan,
        # it is still passed along as context the next time we think for another reason.
        triggers = [e for e in bb.events if e not in self.PASSIVE_EVENTS]
        return bool(triggers) or current.args.get("_done") or now - self._last > self.max_period

    PASSIVE_EVENTS = frozenset({"heard_voice"})

    async def think(self, bb: Blackboard, plugin: GamePlugin, current: Intent) -> Intent:
        self._busy, self._last = True, time.monotonic()
        events = bb.pop_events()
        try:
            if not self.llm.available:
                return plugin.fallback_intent(bb)
            sys = SYSTEM.format(game=plugin.name, rules=plugin.rules,
                                intents="\n".join(f"- {k}: {v}" for k, v in plugin.intents.items()))
            user = json.dumps({"state": plugin.summarize(bb), "events": events,
                               "current_intent": current.name}, ensure_ascii=False)
            data = await self.llm.chat_json([{"role": "system", "content": sys},
                                             {"role": "user", "content": user}],
                                            temperature=0.4, max_tokens=150, priority="low")
            intent = parse_intent(data, plugin.intents, plugin.default_intent)
            log.info("LLM intent: %s %s (%s)", intent.name, intent.args, intent.reason)
            return intent
        except LLMError as e:
            log.warning("strategy LLM failed, using fallback: %s", e)
            return plugin.fallback_intent(bb)
        finally:
            self._busy = False
