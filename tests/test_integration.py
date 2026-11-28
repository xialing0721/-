"""Integration tests over real sockets: a fake VRChat (OSC/UDP) and a fake DeepSeek (HTTP)."""
import asyncio
import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from pythonosc.dispatcher import Dispatcher
from pythonosc.osc_server import BlockingOSCUDPServer, ThreadingOSCUDPServer
from pythonosc.udp_client import SimpleUDPClient

from vrc_ai.blackboard import Blackboard, Entity
from vrc_ai.chat import Chat
from vrc_ai.config import Config
from vrc_ai.deepseek import DeepSeekClient, LLMError
from vrc_ai.games import TagGame
from vrc_ai.intent import Action, Intent
from vrc_ai.main import Agent
from vrc_ai.osc_io import OscIO
from vrc_ai.strategist import Strategist


def free_port(kind=socket.SOCK_DGRAM):
    s = socket.socket(socket.AF_INET, kind)
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


# ---------------- fake VRChat ----------------
class FakeVRChat:
    """Listens where VRChat listens (9000) and can push avatar params like VRChat does (9001)."""

    def __init__(self):
        self.port = free_port()
        self.msgs: list[tuple[str, tuple]] = []
        d = Dispatcher()
        d.set_default_handler(lambda addr, *a: self.msgs.append((addr, a)))
        # one thread, packets handled in arrival order (threaded server could reorder release vs. move)
        self.server = BlockingOSCUDPServer(("127.0.0.1", self.port), d)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def last(self, addr):
        return next((a for ad, a in reversed(self.msgs) if ad == addr), None)

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def vrc():
    v = FakeVRChat()
    yield v
    v.close()


def wait_for(cond, timeout=2.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


def test_osc_messages_reach_vrchat(vrc):
    osc = OscIO("127.0.0.1", vrc.port, free_port())
    osc.apply(Action(forward=2.0, turn=-0.5, jump=True, run=True, emote=3))
    osc.chatbox("x" * 200)
    osc.typing(True)
    assert wait_for(lambda: vrc.last("/chatbox/typing") is not None)
    assert vrc.last("/input/Vertical") == (1.0,)            # clamped
    assert vrc.last("/input/LookHorizontal") == (-0.5,)
    assert vrc.last("/input/Jump") == (1,)
    assert vrc.last("/avatar/parameters/Emote") == (3,)
    text, send, notify = vrc.last("/chatbox/input")
    assert len(text) == 144 and send is True and notify is False
    osc.release_all()
    assert wait_for(lambda: vrc.last("/input/Jump") == (0,))
    assert vrc.last("/input/Vertical") == (0.0,)


def test_avatar_params_from_vrchat_update_blackboard(vrc):
    async def run():
        cfg = Config()
        cfg.mock, cfg.osc_send_port, cfg.osc_recv_port = False, vrc.port, free_port()
        agent = Agent(cfg, llm=DeepSeekClient("", "http://x", "m"))
        await agent.osc.start_server()
        c = SimpleUDPClient("127.0.0.1", cfg.osc_recv_port)
        c.send_message("/avatar/parameters/VelocityX", 3.0)
        c.send_message("/avatar/parameters/VelocityZ", 4.0)
        c.send_message("/avatar/parameters/AI_Enabled", False)
        for _ in range(50):
            await asyncio.sleep(0.02)
            if not agent.bb.ai_enabled and agent.bb.speed:
                break
        assert agent.bb.speed == pytest.approx(5.0) and agent.bb.speed_known
        assert agent.bb.ai_enabled is False
        out = agent.control_tick(0.05, True)                 # kill switch -> all zero
        assert out == Action.stop()
        agent.osc.close()
    asyncio.run(run())


# ---------------- fake DeepSeek ----------------
class FakeDeepSeek:
    def __init__(self, reply="{}", status=200, delay=0.0):
        self.reply, self.status, self.delay = reply, status, delay
        self.chunk_delay = 0.01
        self.requests: list[dict] = []
        self.headers: list[dict] = []
        outer = self

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append(body)
                outer.headers.append(dict(self.headers))
                time.sleep(outer.delay)
                content = outer.reply(body) if callable(outer.reply) else outer.reply
                if body.get("stream") and outer.status == 200:      # server-sent events, 2 chars per chunk
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    for i in range(0, len(content), 2):
                        chunk = {"choices": [{"delta": {"content": content[i:i + 2]}}]}
                        self.wfile.write(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode())
                        self.wfile.flush()
                        time.sleep(outer.chunk_delay)
                    self.wfile.write(b"data: [DONE]\n\n")
                    return
                data = json.dumps({"choices": [{"message": {"role": "assistant", "content": content}}]}).encode()
                self.send_response(outer.status)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *a):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def test_deepseek_request_format():
    ds = FakeDeepSeek(reply='{"intent": "flee", "args": {}, "say": "救命", "reason": "鬼来了"}')
    try:
        c = DeepSeekClient("sk-test", ds.url, "deepseek-chat", timeout=2)
        out = asyncio.run(c.chat_json([{"role": "user", "content": "hi"}]))
        assert out["intent"] == "flee"
        req, hdr = ds.requests[0], ds.headers[0]
        assert req["model"] == "deepseek-chat"
        assert req["response_format"] == {"type": "json_object"}
        assert hdr["Authorization"] == "Bearer sk-test"
    finally:
        ds.close()


@pytest.mark.parametrize("kw", [{"status": 500}, {"reply": "not json"}, {"delay": 1.5}])
def test_deepseek_errors_become_llmerror(kw):
    ds = FakeDeepSeek(**kw)
    try:
        c = DeepSeekClient("sk", ds.url, "m", timeout=0.5)
        with pytest.raises(LLMError):
            asyncio.run(c.chat_json([{"role": "user", "content": "x"}]))
    finally:
        ds.close()


def test_deepseek_local_rate_limit():
    ds = FakeDeepSeek(reply="ok")
    try:
        c = DeepSeekClient("sk", ds.url, "m", timeout=2, max_calls_per_min=2)
        asyncio.run(c.chat([{"role": "user", "content": "1"}]))
        asyncio.run(c.chat([{"role": "user", "content": "2"}]))
        with pytest.raises(LLMError, match="rate"):
            asyncio.run(c.chat([{"role": "user", "content": "3"}]))
        assert len(ds.requests) == 2
    finally:
        ds.close()


def test_strategist_prompt_contains_whitelist_and_state():
    ds = FakeDeepSeek(reply='{"intent": "hide", "reason": "far"}')
    try:
        bb = Blackboard(game_state={"tag_active": True})
        bb.entities = [Entity("ghost", 12, 90, {"player", "tagger"})]
        s = Strategist(DeepSeekClient("sk", ds.url, "m", timeout=2))
        it = asyncio.run(s.think(bb, TagGame(), Intent("wander")))
        assert it.name == "hide" and it.source == "llm"
        sys_msg, user_msg = ds.requests[0]["messages"]
        for k in TagGame.intents:
            assert k in sys_msg["content"]
        state = json.loads(user_msg["content"])
        assert state["state"]["tagger_dist"] == 12 and state["current_intent"] == "wander"
    finally:
        ds.close()


def test_chat_reply_goes_to_chatbox_in_chunks(vrc):
    long = "这是一个很长的回复。" * 30
    ds = FakeDeepSeek(reply=long)
    try:
        osc = OscIO("127.0.0.1", vrc.port, free_port())
        chat = Chat(osc, DeepSeekClient("sk", ds.url, "m", timeout=2), "persona", min_interval=1.6)
        asyncio.run(chat.reply("Alice", "你好"))
        assert "Alice: 你好" in ds.requests[0]["messages"][-1]["content"]
        n = len(chat.queue)
        assert n >= 2
        chat.flush(now=100.0)
        chat.flush(now=100.5)                 # too soon: rate limited
        assert len(chat.queue) == n - 1
        chat.flush(now=102.0)
        assert len(chat.queue) == n - 2
        assert wait_for(lambda: len([m for m in vrc.msgs if m[0] == "/chatbox/input"]) == 2)
        typing = [a for ad, a in vrc.msgs if ad == "/chatbox/typing"]
        assert typing == [(True,), (False,)]
    finally:
        ds.close()


def test_full_agent_with_fake_deepseek_and_vrchat(vrc):
    """End to end: agent talks to fake VRChat, strategist calls fake DeepSeek, intent is applied."""
    ds = FakeDeepSeek(reply='{"intent": "chase", "args": {"target": "player1"}, "say": "我来抓你啦", "reason": "t"}')
    try:
        cfg = Config()
        cfg.mock = False
        cfg.osc_send_port, cfg.osc_recv_port = vrc.port, free_port()
        cfg.strategy_min_period = 0.1
        from vrc_ai.perception import MockPerception
        agent = Agent(cfg, perception=MockPerception(seed=2),
                      llm=DeepSeekClient("sk", ds.url, "deepseek-chat", timeout=2))
        agent.bb.game_state.update(tag_active=True, i_am_tagger=True)
        asyncio.run(agent.run(seconds=2.5))
        assert ds.requests, "strategist never called DeepSeek"
        assert agent.intent.name == "chase" and agent.intent.source == "llm"
        chats = [a[0] for ad, a in vrc.msgs if ad == "/chatbox/input"]
        assert any("AI" in c for c in chats) and any("抓你" in c for c in chats)
        assert vrc.last("/input/Vertical") == (0.0,)            # released on shutdown
    finally:
        ds.close()


def test_watchdog_releases_inputs_when_loop_stalls():
    async def run():
        cfg = Config()
        cfg.mock = True
        agent = Agent(cfg, llm=DeepSeekClient("", "http://x", "m"))
        agent.osc.apply(Action(forward=1))
        agent.last_tick = time.monotonic() - 5
        task = asyncio.create_task(agent.watchdog())
        await asyncio.sleep(0.7)
        task.cancel()
        assert ("/input/Vertical", 0.0) in agent.osc.sent[-6:]
    asyncio.run(run())
