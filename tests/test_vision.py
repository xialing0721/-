import time

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from vrc_ai.blackboard import Blackboard
from vrc_ai.games import TagGame
from vrc_ai.intent import Action
from vrc_ai.perception import ScreenPerception
from vrc_ai.vision import EntityTracker, NameplateConfig, TextBox, nameplates_to_entities
from vrc_ai.vision.nameplates import bearing_from_x, distance_from_height

import os as _os

FONT = next((p for p in ["/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
                         r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf"]
             if _os.path.exists(p)), "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc")


# ---------- geometry ----------
def test_bearing_projection():
    assert bearing_from_x(640, 1280, 90) == pytest.approx(0)
    assert bearing_from_x(1280, 1280, 90) == pytest.approx(45)
    assert bearing_from_x(0, 1280, 90) == pytest.approx(-45)
    assert 0 < bearing_from_x(960, 1280, 90) < 45


def test_distance_inverse_to_height():
    cfg = NameplateConfig(ref_height_px_at_1m=60)
    assert distance_from_height(60, 1080, cfg) == pytest.approx(1.0)
    assert distance_from_height(15, 1080, cfg) == pytest.approx(4.0)
    assert distance_from_height(30, 540, cfg) == pytest.approx(1.0)   # resolution-independent


def test_filters_ui_low_score_self_and_duplicates():
    boxes = [TextBox("Alice", 100, 300, 200, 320, 0.95),
             TextBox("Alice", 102, 301, 198, 319, 0.70),
             TextBox("Quick Menu", 500, 300, 600, 320, 0.99),
             TextBox("Bob", 700, 300, 760, 320, 0.30),
             TextBox("Me", 640, 300, 700, 320, 0.99),
             TextBox("Carol", 640, 5, 700, 20, 0.99)]           # top HUD strip, outside region
    ents = nameplates_to_entities(boxes, 1280, 720, NameplateConfig(self_name="Me"))
    assert [e["name"] for e in ents] == ["Alice"] and ents[0]["score"] == 0.95


# ---------- tracker ----------
def test_tracker_smooths_rotates_and_forgets():
    t = EntityTracker(alpha=0.5, forget_after=1.0)
    t.observe([{"name": "A", "distance": 4, "bearing": 10}], now=0)
    t.observe([{"name": "A", "distance": 2, "bearing": 30}], now=0.2)
    e = t.entities(0.2)[0]
    assert e.distance == pytest.approx(3) and e.bearing == pytest.approx(20)
    t.rotate(30)                                   # we turned right 30°
    assert t.entities(0.3)[0].bearing == pytest.approx(-10)
    t.rotate(200)
    assert -180 <= t.entities(0.3)[0].bearing <= 180
    assert t.entities(2.0) == []


# ---------- HUD parsing ----------
@pytest.mark.parametrize("text,it,tagger", [
    ("You are IT! Catch someone", True, None),
    ("你是鬼 快去抓人", True, None),
    ("Alice is IT", False, "Alice"),
    ("小明 是鬼", False, "小明"),
])
def test_tag_hud_parsing(text, it, tagger):
    bb = Blackboard(screen_text=text)
    TagGame().update_state(bb)
    assert bb.game_state.get("tag_active")
    assert bool(bb.game_state.get("i_am_tagger")) == it
    assert bb.game_state.get("tagger") == tagger


def test_tag_hud_events():
    bb, g = Blackboard(), TagGame()
    bb.screen_text = "You are it"
    g.update_state(bb)
    bb.screen_text = "You are safe"
    g.update_state(bb)
    assert bb.events == ["became_tagger", "no_longer_tagger"]


# ---------- real OCR on synthetic screenshots ----------
def render(nameplates, hud=None, size=(1280, 720)):
    """nameplates: [(name, cx, cy, font_px)]. Dark-ish 3D-ish background + white-on-dark plates like VRChat."""
    w, h = size
    img = Image.new("RGB", size, (70, 90, 110))
    d = ImageDraw.Draw(img)
    d.rectangle([0, h * 0.6, w, h], fill=(60, 70, 50))                 # floor
    for name, cx, cy, px in nameplates:
        f = ImageFont.truetype(FONT, px)
        x0, y0, x1, y1 = d.textbbox((0, 0), name, font=f)
        tw, th = x1 - x0, y1 - y0
        pad = px // 3
        d.rounded_rectangle([cx - tw / 2 - pad, cy - th / 2 - pad, cx + tw / 2 + pad, cy + th / 2 + pad],
                            radius=pad, fill=(20, 20, 30))
        d.text((cx - tw / 2 - x0, cy - th / 2 - y0), name, font=f, fill=(255, 255, 255))
    if hud:
        f = ImageFont.truetype(FONT, 30)
        d.text((w * 0.3, h * 0.9), hud, font=f, fill=(255, 230, 0))
    return np.asarray(img)


@pytest.fixture(scope="module")
def ocr():
    pytest.importorskip("rapidocr_onnxruntime")
    from vrc_ai.vision.ocr import RapidOcrBackend
    return RapidOcrBackend()


def test_ocr_finds_players_with_correct_geometry(ocr):
    img = render([("Alice", 300, 250, 40), ("BobTheBuilder", 1000, 300, 16), ("小明同学", 640, 280, 28)])
    sp = ScreenPerception(ocr=ocr, cfg=NameplateConfig(min_score=0.5))
    dets, hud = sp.process_frame(img)
    by = {d["name"]: d for d in dets}
    assert {"Alice", "BobTheBuilder", "小明同学"} <= set(by), by
    assert by["Alice"]["bearing"] < -10 < by["小明同学"]["bearing"] < 10 < by["BobTheBuilder"]["bearing"]
    # bigger plate = closer
    assert by["Alice"]["distance"] < by["小明同学"]["distance"] < by["BobTheBuilder"]["distance"]


def test_ocr_hud_drives_tag_game(ocr):
    img = render([("Alice", 400, 260, 30)], hud="Alice is IT")
    sp = ScreenPerception(ocr=ocr, cfg=NameplateConfig(min_score=0.5), clock=lambda: 0.0)
    sp._pending = sp.process_frame(img)
    bb = Blackboard()
    sp.update(bb, 0.05)
    TagGame().update_state(bb)
    assert "is IT" in bb.screen_text or "is it" in bb.screen_text.lower()
    sp.update(bb, 0.05)                              # second update applies the tagger tag
    alice = next(e for e in bb.entities if e.name == "Alice")
    assert "tagger" in alice.tags and bb.game_state["tagger"] == "Alice"
    assert TagGame().fallback_intent(bb).name == "flee"   # Alice is close & it -> run


class FakeCapture:
    def __init__(self, frames):
        self.frames, self.i = frames, 0

    def grab(self):
        f = self.frames[min(self.i, len(self.frames) - 1)]
        self.i += 1
        return f


def test_background_thread_end_to_end(ocr):
    cap = FakeCapture([render([("Alice", 640, 260, 30)])])
    sp = ScreenPerception(cap, ocr, NameplateConfig(min_score=0.5), ocr_period=0.05)
    bb = Blackboard()
    sp.start()
    try:
        end = time.monotonic() + 10
        while not bb.entities and time.monotonic() < end:
            sp.update(bb, 0.05)
            time.sleep(0.05)
    finally:
        sp.stop()
    assert bb.entities and bb.entities[0].name == "Alice"
    assert abs(bb.entities[0].bearing) < 5
    # dead reckoning: turning right moves her left until the next OCR frame
    sp.stop()
    time.sleep(0.2)
    sp.update(bb, 0.0)                               # consume any frame still in flight
    b0 = bb.entities[0].bearing
    sp.last_action = Action(turn=1.0)
    sp.update(bb, 0.1)
    assert bb.entities[0].bearing == pytest.approx(b0 - 9, abs=0.5)


def test_bad_frame_does_not_kill_thread():
    class Boom:
        def __init__(self):
            self.n = 0

        def grab(self):
            self.n += 1
            raise RuntimeError("window minimised")
    cap = Boom()
    sp = ScreenPerception(cap, object(), ocr_period=0.01)
    sp.start()
    time.sleep(0.2)
    sp.stop()
    assert cap.n > 3
