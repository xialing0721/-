"""VRChat OSC send/receive."""
from __future__ import annotations

import asyncio
import logging
from typing import Any, Callable

from .intent import Action

log = logging.getLogger(__name__)


class OscIO:
    def __init__(self, host: str, send_port: int, recv_port: int, mock: bool = False):
        self.host, self.send_port, self.recv_port, self.mock = host, send_port, recv_port, mock
        self._client = None
        self._transport = None
        self.sent: list[tuple[str, Any]] = []        # recorded in mock mode (last 500)
        self.chat_log: list[str] = []                 # every chatbox line ever sent (debugging / tests)
        self._handlers: list[Callable[[str, Any], None]] = []
        if not mock:
            from pythonosc.udp_client import SimpleUDPClient
            self._client = SimpleUDPClient(host, send_port)

    def on_message(self, fn: Callable[[str, Any], None]) -> None:
        self._handlers.append(fn)

    async def start_server(self) -> None:
        if self.mock:
            return
        from pythonosc.dispatcher import Dispatcher
        from pythonosc.osc_server import AsyncIOOSCUDPServer

        disp = Dispatcher()
        disp.set_default_handler(lambda addr, *a: [h(addr, a[0] if len(a) == 1 else a) for h in self._handlers])
        server = AsyncIOOSCUDPServer(("127.0.0.1", self.recv_port), disp, asyncio.get_running_loop())
        self._transport, _ = await server.create_serve_endpoint()
        log.info("OSC listening on %s", self.recv_port)

    def send(self, addr: str, value: Any) -> None:
        if self.mock:
            self.sent.append((addr, value))
            del self.sent[:-500]
            return
        self._client.send_message(addr, value)

    # ---- high level ----
    def apply(self, a: Action) -> None:
        a = a.clamp()
        self.send("/input/Vertical", a.forward)
        self.send("/input/Horizontal", a.strafe)
        self.send("/input/LookHorizontal", a.turn)
        self.send("/input/Jump", 1 if a.jump else 0)
        self.send("/input/Run", 1 if a.run else 0)
        if a.emote is not None:
            self.send("/avatar/parameters/Emote", int(a.emote))

    def release_all(self) -> None:
        self.apply(Action.stop())

    def chatbox(self, text: str, notify: bool = False) -> None:
        self.chat_log.append(text[:144])
        self.send("/chatbox/input", [text[:144], True, notify])

    def typing(self, on: bool) -> None:
        self.send("/chatbox/typing", bool(on))

    def close(self) -> None:
        self.release_all()
        if self._transport:
            self._transport.close()
