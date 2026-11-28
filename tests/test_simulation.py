"""Behaviour tests in the mock world: does the AI actually play?"""
import math

from vrc_ai.config import Config
from vrc_ai.deepseek import DeepSeekClient
from vrc_ai.main import Agent
from vrc_ai.perception import MockPerception


def make_agent(seed=0):
    cfg = Config()
    cfg.mock = True
    return Agent(cfg, perception=MockPerception(seed=seed), llm=DeepSeekClient("", "http://x", "m"))


def simulate(agent, seconds, dt=0.05):
    n_tac = round(0.2 / dt)
    for i in range(int(seconds / dt)):
        agent.control_tick(dt, i % n_tac == 0)
        if agent.intent.args.get("_done") or i % 40 == 0:        # local strategist stand-in
            agent.intent = agent.plugin.fallback_intent(agent.bb)


def dist(agent, name):
    return next(e.distance for e in agent.bb.entities if e.name == name)


def test_flee_increases_distance_from_tagger():
    a = make_agent(seed=3)
    p = a.perception
    p.x, p.y = 0, 0
    p.players["player0"] = [0, 4]                     # tagger right in front
    a.bb.game_state.update(tag_active=True, tagger="player0")
    a.control_tick(0.05, True)
    d0 = dist(a, "player0")
    simulate(a, 4)
    assert dist(a, "player0") > d0 + 3


def test_chase_closes_distance_when_tagger():
    a = make_agent(seed=4)
    p = a.perception
    p.players = {"runner": [10, -10]}
    a.bb.game_state.update(tag_active=True, i_am_tagger=True)
    a.control_tick(0.05, True)
    d0 = dist(a, "runner")
    simulate(a, 6)
    assert dist(a, "runner") < d0 / 3


def test_gets_unstuck_from_wall():
    a = make_agent(seed=5)
    p = a.perception
    p.players = {}
    p.x, p.y, p.heading = 0, 19.9, 0                  # facing the wall at y=20
    from vrc_ai.intent import Action
    for plug in a.plugins:                           # tactics insist on walking straight into the wall
        plug.tick = lambda bb, intent, dt: Action(forward=1.0)
    for i in range(int(4 / 0.05)):
        a.control_tick(0.05, i % 4 == 0)
    assert "stuck" in a.bb.events, "reflex never fired"
    assert p.y < 19.5, "AI stayed pinned against the wall"


def test_idle_approach_stops_near_player():
    a = make_agent(seed=6)
    p = a.perception
    p.players = {"bob": [0, 6]}
    p.rng.uniform = lambda lo, hi: 0.0               # bob stands still
    from vrc_ai.intent import Intent
    a.intent = Intent("approach", {"target": "bob"})
    for i in range(200):
        a.control_tick(0.05, i % 4 == 0)
        if a.intent.args.get("_done"):
            break
    assert a.intent.args.get("_done")
    assert 1.0 < dist(a, "bob") < 2.5
