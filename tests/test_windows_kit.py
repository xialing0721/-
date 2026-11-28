"""The Windows kit: .env loading, setup wizard, and the hands-on self-test against fake VRChat/DeepSeek/AnyaDance."""
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

from pythonosc.udp_client import SimpleUDPClient

from fake_anyadance import FakeAnyaDance
from test_integration import FakeDeepSeek, FakeVRChat, free_port

ROOT = Path(__file__).resolve().parent.parent


def test_env_file_loading(tmp_path, monkeypatch):
    from vrc_ai import config
    f = tmp_path / ".env"
    f.write_text("﻿# comment\nVRC_TEST_A=hello\nVRC_TEST_B=\"quoted\"\nVRC_TEST_C=from_file\n", encoding="utf-8")
    monkeypatch.setenv("VRC_TEST_C", "from_env")
    vals = config.load_env_file(f)
    assert vals["VRC_TEST_A"] == "hello" and os.environ["VRC_TEST_B"] == "quoted"
    assert os.environ["VRC_TEST_C"] == "from_env"                 # real env wins
    for k in ("VRC_TEST_A", "VRC_TEST_B"):
        monkeypatch.delenv(k)


def test_setup_wizard_writes_env(tmp_path):
    env_file = tmp_path / ".env"
    answers = "\n".join(["Bearer sk-test-123", "MyAvatar", "y", "n", "n"]) + "\n"
    env = {**os.environ, "VRC_AI_ENV_FILE": str(env_file), "PYTHONUTF8": "1"}
    r = subprocess.run([sys.executable, "-m", "vrc_ai.setup_wizard"], input=answers, capture_output=True,
                       text=True, cwd=ROOT, env=env, timeout=60)
    assert r.returncode == 0, r.stderr
    text = env_file.read_text(encoding="utf-8")
    assert "DEEPSEEK_API_KEY=sk-test-123" in text                 # "Bearer " prefix stripped
    assert "VRC_SELF_NAME=MyAvatar" in text and "VRC_AI_VISION=1" in text and "VRC_AI_VOICE=0" in text


def test_selftest_against_fakes(tmp_path):
    vrc = FakeVRChat()                                            # VRChat listening for OSC
    recv_port = free_port()                                       # where "VRChat" sends avatar params
    drv = FakeAnyaDance()
    ds = FakeDeepSeek(reply="你好呀！")
    stop = threading.Event()

    def push_params():
        c = SimpleUDPClient("127.0.0.1", recv_port)
        while not stop.is_set():
            c.send_message("/avatar/parameters/VelocityX", 0.5)
            c.send_message("/avatar/parameters/AI_Enabled", True)
            time.sleep(0.2)
    threading.Thread(target=push_params, daemon=True).start()
    report = tmp_path / "report.txt"
    env_file = tmp_path / ".env"
    env_file.write_text("DEEPSEEK_API_KEY=sk-secret-should-not-leak\n", encoding="utf-8")
    env = {**os.environ, "PYTHONUTF8": "1", "VRC_AI_ENV_FILE": str(env_file),
           "VRC_AI_SELFTEST_REPORT": str(report), "DEEPSEEK_BASE_URL": ds.url,
           "VRC_OSC_SEND_PORT": str(vrc.port), "VRC_OSC_RECV_PORT": str(recv_port),
           "ANYADANCE_PORT": str(drv.port)}
    env.pop("DEEPSEEK_API_KEY", None)
    try:
        r = subprocess.run([sys.executable, "-m", "vrc_ai.selftest", "--yes", "--only",
                            "env", "deepseek", "osc", "anyadance"],
                           capture_output=True, text=True, cwd=ROOT, env=env, timeout=120)
    finally:
        stop.set()
        drv.close()
        ds.close()
        vrc.close()
    text = report.read_text(encoding="utf-8")
    assert r.returncode == 0, r.stderr[-2000:]
    for step in ("deepseek", "osc.chatbox", "osc.move", "osc.feedback", "osc.killswitch", "anyadance.driver"):
        assert any(line.split()[:2] == ["PASS", step] for line in text.splitlines() if line.strip()), (step, text)
    assert "sk-secret-should-not-leak" not in text
    assert vrc.last("/chatbox/input")[0].startswith("🤖")
    assert drv.frames and drv.errors == []
