"""Entry point: schedules perception / reflex / tactics / strategy / chat loops.

    python -m vrc_ai.main            # real VRChat (OSC on 127.0.0.1:9000/9001)
    VRC_AI_MOCK=1 python -m vrc_ai.main --seconds 20   # offline simulation
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import time

from .blackboard import Blackboard
from .chat import Chat
from .config import Config
from .deepseek import DeepSeekClient
from .games import PLUGINS, select_plugin
from .intent import Action, Intent
from .osc_io import OscIO
from .perception import MockPerception, Perception
from .reflex import Reflex
from .strategist import Strategist

log = logging.getLogger("vrc_ai")


class Agent:
    def __init__(self, cfg: Config, perception: Perception | None = None, osc: OscIO | None = None,
                 llm: DeepSeekClient | None = None):
        self.cfg = cfg
        self.bb = Blackboard()
        self.osc = osc or OscIO(cfg.osc_host, cfg.osc_send_port, cfg.osc_recv_port, mock=cfg.mock)
        self.perception = perception or (MockPerception() if cfg.mock else Perception())
        self.llm = llm or DeepSeekClient(cfg.api_key, cfg.base_url, cfg.model, cfg.llm_timeout,
                                         cfg.llm_max_calls_per_min)
        self.plugins = [P() for P in PLUGINS]
        self.plugin = self.plugins[-1]
        self.intent: Intent = self.plugin.fallback_intent(self.bb)
        self.reflex = Reflex()
        self.strategist = Strategist(self.llm, cfg.strategy_min_period, cfg.strategy_max_period)
        self.chat = Chat(self.osc, self.llm, cfg.persona, cfg.chat_min_interval)
        self.action = Action.stop()
        self.last_tick = time.monotonic()
        self.clock = 0.0          # control-loop time, advances by dt (same in live and simulated runs)
        self.osc.on_message(lambda a, v: self.perception.on_osc(self.bb, a, v))

    # ---- one control tick (perception + reflex + tactics) ----
    def control_tick(self, dt: float, run_tactics: bool) -> Action:
        self.clock += dt
        self.perception.update(self.bb, dt)
        p = select_plugin(self.bb, self.plugins)
        if p is not self.plugin:
            log.info("game switched: %s -> %s", self.plugin.name, p.name)
            self.plugin = p
            self.intent = p.fallback_intent(self.bb)
            self.bb.push_event(f"game_changed:{p.name}")
        if run_tactics:
            self.action = self.plugin.tick(self.bb, self.intent, self.cfg.tactics_period)
        override = self.reflex.check(self.bb, self.action, now=self.clock)
        out = override or self.action
        self.osc.apply(out)
        if isinstance(self.perception, MockPerception):
            self.perception.last_action = out
        self.last_tick = time.monotonic()
        return out

    async def control_loop(self) -> None:
        n_per_tactic = max(1, round(self.cfg.tactics_period / self.cfg.reflex_period))
        i = 0
        while True:
            self.control_tick(self.cfg.reflex_period, i % n_per_tactic == 0)
            i += 1
            await asyncio.sleep(self.cfg.reflex_period)

    async def strategy_loop(self) -> None:
        while True:
            now = time.monotonic()
            if self.strategist.should_think(self.bb, self.intent, now):
                new = await self.strategist.think(self.bb, self.plugin, self.intent)
                if new.name != self.intent.name or new.args != self.intent.args:
                    log.info("intent: %s -> %s %s [%s]", self.intent.name, new.name, new.args, new.source)
                self.intent = new
                if new.say:
                    self.chat.say(new.say)
            await asyncio.sleep(0.25)

    async def watchdog(self) -> None:
        while True:
            await asyncio.sleep(0.5)
            if time.monotonic() - self.last_tick > 1.0:
                log.error("control loop stalled, releasing inputs")
                self.osc.release_all()

    async def run(self, seconds: float | None = None) -> None:
        await self.osc.start_server()
        self.chat.say("你好～我是 AI 控制的角色 (DeepSeek)")
        tasks = [asyncio.create_task(c) for c in (
            self.control_loop(), self.strategy_loop(), self.watchdog(),
            self.chat.run(self.bb, lambda: str(self.plugin.summarize(self.bb))))]
        try:
            if seconds:
                await asyncio.sleep(seconds)
            else:
                await asyncio.gather(*tasks)
        finally:
            for t in tasks:
                t.cancel()
            self.osc.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=None, help="stop after N seconds")
    ap.add_argument("--mock", action="store_true", help="offline simulation, no VRChat needed")
    ap.add_argument("--tag", action="store_true", help="(mock) start a tag game where player0 is the tagger")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = Config()
    cfg.mock = cfg.mock or args.mock
    agent = Agent(cfg)
    if args.tag:
        agent.bb.game_state.update(tag_active=True, tagger="player0")
    try:
        asyncio.run(agent.run(args.seconds))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
