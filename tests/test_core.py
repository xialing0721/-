import asyncio

from vrc_ai.blackboard import Blackboard, Entity
from vrc_ai.chat import split_chat
from vrc_ai.config import Config
from vrc_ai.deepseek import DeepSeekClient, LLMError
from vrc_ai.games import IdleWander, TagGame
from vrc_ai.intent import Action, Intent, parse_intent
from vrc_ai.main import Agent
from vrc_ai.reflex import Reflex
from vrc_ai.strategist import Strategist


def test_parse_intent_whitelist():
    allowed = {"chase": "", "flee": ""}
    assert parse_intent({"intent": "flee", "say": "跑!"}, allowed, "chase").name == "flee"
    bad = parse_intent({"intent": "teleport"}, allowed, "chase")
    assert bad.name == "chase" and bad.source == "local"
    assert parse_intent("garbage", allowed, "chase").name == "chase"


def test_split_chat_limit():
    parts = split_chat("你好，" * 100)
    assert all(len(p) <= 144 for p in parts) and len(parts) > 1


def test_tag_fallback_flee_and_chase():
    bb = Blackboard(game_state={"tag_active": True})
    bb.entities = [Entity("ghost", 5, 10, {"player", "tagger"})]
    g = TagGame()
    assert g.detect(bb)
    assert g.fallback_intent(bb).name == "flee"
    a = g.tick(bb, Intent("flee"), 0.2)
    assert a.run and a.turn < 0          # tagger slightly right -> turn left/away
    bb.game_state["i_am_tagger"] = True
    assert g.fallback_intent(bb).name == "chase"


def test_reflex_unsticks():
    r, bb = Reflex(stuck_after=1.0), Blackboard(speed=0.0, speed_known=True)
    cmd = Action(forward=1.0)
    assert r.check(bb, cmd, now=0.0) is None
    out = r.check(bb, cmd, now=1.5)
    assert out is not None and out.forward < 0 and "stuck" in bb.events


def test_kill_switch():
    bb = Blackboard(ai_enabled=False)
    assert Reflex().check(bb, Action(forward=1)) == Action.stop()


class FakeLLM(DeepSeekClient):
    def __init__(self, reply=None, fail=False):
        super().__init__("x", "http://none", "m")
        self.reply, self.fail = reply, fail

    async def chat_json(self, messages, **kw):
        if self.fail:
            raise LLMError("down")
        return self.reply


def test_strategist_llm_and_fallback():
    bb = Blackboard(game_state={"tag_active": True})
    bb.entities = [Entity("ghost", 4, 0, {"player", "tagger"})]
    s = Strategist(FakeLLM({"intent": "hide", "reason": "test"}))
    assert asyncio.run(s.think(bb, TagGame(), Intent("wander"))).name == "hide"
    s = Strategist(FakeLLM(fail=True))
    out = asyncio.run(s.think(bb, TagGame(), Intent("wander")))
    assert out.name == "flee" and out.source == "local"


def test_agent_runs_offline():
    cfg = Config()
    cfg.mock, cfg.api_key = True, ""
    agent = Agent(cfg, llm=FakeLLM(fail=True))
    agent.bb.game_state.update(tag_active=True, tagger="player0")
    asyncio.run(agent.run(seconds=1.0))
    assert agent.plugin.name == "tag"
    addrs = {a for a, _ in agent.osc.sent}
    assert "/input/Vertical" in addrs and any("AI" in c for c in agent.osc.chat_log)
    assert agent.osc.sent[-1][0].startswith("/input")          # released on exit


def test_idle_wander_approach_done():
    bb = Blackboard()
    bb.entities = [Entity("bob", 1.5, 0, {"player"})]
    it = Intent("approach", {"target": "bob"})
    IdleWander(seed=1).tick(bb, it, 0.2)
    assert it.args["_done"]
