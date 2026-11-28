import asyncio
import json
import math
import time

import pytest

from fake_anyadance import FakeAnyaDance, validate_device
from vrc_ai.blackboard import Blackboard, Entity
from vrc_ai.intent import Action, parse_intent
from vrc_ai.vr_body import DEVICES, GESTURES, DriverLog, VRBody, quat_euler, rotate_y


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def yaw_of(q):
    """Facing yaw (deg, + = right) of a quaternion: where body-local -Z ends up."""
    x, y, z, w = q
    fz = (-(1 - 2 * (x * x + y * y)), -(2 * (x * z + w * y)))   # -Z column -> (z, x) components
    fwd_z, fwd_x = fz
    return math.degrees(math.atan2(fwd_x, -fwd_z))


def test_math_conventions():
    assert rotate_y((0, 0, -1), 90) == pytest.approx((1, 0, 0), abs=1e-9)        # facing right
    assert yaw_of(quat_euler(yaw=30)) == pytest.approx(30)
    assert yaw_of(quat_euler(yaw=-120)) == pytest.approx(-120)


def test_every_frame_passes_driver_validation_in_all_gestures():
    clk = Clock()
    b = VRBody(clock=clk)
    for g in [None, *GESTURES]:
        b.apply(Action(forward=0.5, turn=1.0, jump=True, gesture=g, look=20))
        for _ in range(int(3 / 0.05)):
            clk.t += 0.05
            f = b.tick()
            data = json.dumps(f, separators=(",", ":")).encode()
            assert len(data) < 8192
            assert set(f["devices"]) == set(DEVICES)
            for name, d in f["devices"].items():
                assert validate_device(d) is None, (g, name, d)
                q = d["pose"]["rotation_xyzw"]
                assert sum(c * c for c in q) == pytest.approx(1, abs=1e-4)
            assert f["devices"]["hmd"]["pose"]["position"][1] > 1.3


def test_locomotion_mapping_and_turning():
    clk = Clock()
    b = VRBody(clock=clk, turn_rate_dps=90)
    b.tick()
    b.apply(Action(forward=0.8, strafe=-0.3, turn=1.0, jump=True))
    for _ in range(10):
        clk.t += 0.1
        f = b.tick()
    left, right = f["inputs"]["left_controller"], f["inputs"]["right_controller"]
    assert left["joystick_y"] == 0.8 and left["joystick_x"] == -0.3 and right["a_click"] is True
    assert b.state.rig_yaw == pytest.approx(90, abs=1)             # 1 s at 90°/s
    hip_q = f["devices"]["hip"]["pose"]["rotation_xyzw"]
    assert yaw_of(hip_q) == pytest.approx(90, abs=2)
    lc = f["devices"]["left_controller"]["pose"]["position"]
    assert lc[2] < -0.1                                             # left hand now in front-ish (-Z) after right turn
    b.release_all()
    assert b.state.move_y == 0 and b.state.turn == 0 and not b.state.jump


def test_gestures_move_the_right_parts():
    clk = Clock()
    b = VRBody(clock=clk)
    rest = b.tick()["devices"]["right_controller"]["pose"]["position"]
    b.apply(Action(gesture="wave"))
    clk.t += 0.6
    f = b.tick()
    assert f["devices"]["right_controller"]["pose"]["position"][1] > rest[1] + 0.5      # hand up
    assert f["inputs"]["right_controller"]["finger_bends"]["index"] == 0.0              # open hand
    clk.t += 5
    b.tick()
    assert b.state.gesture is None                                                     # auto-ends

    b.apply(Action(gesture="point"))
    clk.t += 0.5
    f = b.tick()
    assert f["inputs"]["right_controller"]["finger_bends"]["middle"] == 1.0
    assert f["devices"]["right_controller"]["pose"]["position"][2] < -0.4             # arm forward

    b.apply(Action(gesture="nod"))
    pitches = []
    for _ in range(12):
        clk.t += 0.05
        q = b.tick()["devices"]["hmd"]["pose"]["rotation_xyzw"]
        pitches.append(q[0])
    assert max(pitches) - min(pitches) > 0.1                                           # head moves


def test_head_look_is_smooth_and_limited():
    clk = Clock()
    b = VRBody(clock=clk, look_limit=35)
    b.apply(Action(look=90))
    clk.t += 0.05
    b.tick()
    assert 0 < b.state.look_yaw < 35
    for _ in range(40):
        clk.t += 0.05
        b.tick()
    assert b.state.look_yaw == pytest.approx(35, abs=0.5)


def test_streaming_to_fake_driver_and_log_feedback():
    drv = FakeAnyaDance()
    logl = DriverLog()
    logl.start()
    b = VRBody(port=drv.port, rate=60)
    try:
        time.sleep(0.2)
        b.start()
        b.apply(Action(forward=1.0, gesture="dance"))
        time.sleep(1.0)
        b.stop()
        time.sleep(0.3)
        drv.haptic()
        time.sleep(0.3)
    finally:
        drv.close()
        logl.stop()
    assert 45 <= len(drv.frames) <= 75, len(drv.frames)          # ~60 Hz
    assert drv.rejected == 0 and drv.errors == []
    assert set(drv.state) == set(DEVICES)
    assert drv.inputs["left_controller"]["joystick_y"] == 0.0    # released on stop
    assert logl.accepted >= 45 and logl.rejected == 0
    assert logl.haptics and logl.haptics[-1]["amplitude"] == 0.75


def test_fake_driver_rejects_bad_frames():
    drv = FakeAnyaDance(report=False)
    try:
        assert drv.process(b"x" * 9000)[0] is False
        assert drv.process(json.dumps({"version": 2, "devices": {}}).encode())[0] is False
        bad = {"version": 1, "devices": {"hmd": {"valid": True, "connected": True,
                                                  "pose": {"position": [0, 1.5, 40], "rotation_xyzw": [0, 0, 0, 1]}}}}
        assert drv.process(json.dumps(bad).encode())[0] is False
        low = {"version": 1, "devices": {"hmd": {"valid": True, "connected": True,
                                                  "pose": {"position": [0, -1, 0], "rotation_xyzw": [0, 0, 0, 1]}}}}
        ok, devs, clamped, _ = drv.process(json.dumps(low).encode())
        assert ok and clamped == ["hmd"]
    finally:
        drv.close()


def test_llm_gesture_parsing():
    it = parse_intent({"intent": "wander", "gesture": "nod"}, {"wander": ""}, "wander")
    assert it.gesture == "nod"
    assert parse_intent({"intent": "wander", "gesture": "backflip"}, {"wander": ""}, "wander").gesture is None


def test_agent_drives_vr_body_with_gaze_and_llm_gesture():
    from test_integration import FakeDeepSeek
    from vrc_ai.config import Config
    from vrc_ai.deepseek import DeepSeekClient
    from vrc_ai.main import Agent
    from vrc_ai.perception import MockPerception

    drv = FakeAnyaDance(report=False)
    ds = FakeDeepSeek(reply='{"intent": "wander", "gesture": "wave", "say": "嗨", "reason": "有人"}')
    try:
        cfg = Config()
        cfg.mock, cfg.strategy_min_period = True, 0.1
        body = VRBody(port=drv.port)
        p = MockPerception(seed=1)
        p.players = {"Alice": [3, 4]}                       # ~5 m away, ahead-right
        agent = Agent(cfg, perception=p, llm=DeepSeekClient("sk", ds.url, "m", timeout=2), body=body)
        asyncio.run(agent.run(seconds=2.5))           # chatbox: greeting first, then 1.6 s rate limit
        assert drv.frames and drv.errors == []
        gestures_seen = any(f["inputs"]["right_controller"]["finger_bends"]["index"] == 0.0 for f in drv.frames)
        assert gestures_seen, "LLM gesture 'wave' never reached the body"
        assert not any(a.startswith("/input/") and v for a, v in agent.osc.sent), "OSC movement used in VR mode"
        assert any("嗨" in c for c in agent.osc.chat_log)  # chatbox still via OSC
    finally:
        drv.close()
        ds.close()


def test_gaze_targets_nearest_player():
    from vrc_ai.config import Config
    from vrc_ai.deepseek import DeepSeekClient
    from vrc_ai.main import Agent
    cfg = Config()
    cfg.mock = True
    agent = Agent(cfg, llm=DeepSeekClient("", "http://x", "m"), body=VRBody(port=9))
    agent.bb.entities = [Entity("Alice", 3, 25, {"player"}), Entity("Far", 20, -10, {"player"})]
    assert agent.auto_gaze(Action()).look == pytest.approx(25)
    agent.bb.entities = [Entity("Behind", 2, 150, {"player"})]
    assert agent.auto_gaze(Action()).look == 0.0
