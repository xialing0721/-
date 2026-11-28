"""Conversation layer: replies to what the AI hears, feeds the VRChat chatbox with rate limiting."""
from __future__ import annotations

import asyncio
import logging
import time
from collections import deque

from .deepseek import DeepSeekClient, LLMError
from .osc_io import OscIO

log = logging.getLogger(__name__)

BANNED = ("http://", "https://")


def split_chat(text: str, limit: int = 144) -> list[str]:
    text = " ".join(text.split())
    out = []
    while text:
        if len(text) <= limit:
            out.append(text)
            break
        cut = max(text.rfind(p, 0, limit) for p in "。！？!?.，, ")
        cut = cut + 1 if cut > limit // 2 else limit
        out.append(text[:cut].strip())
        text = text[cut:].strip()
    return out


def sanitize(text: str) -> str:
    for b in BANNED:
        text = text.replace(b, "")
    return text.strip()


class Chat:
    def __init__(self, osc: OscIO, llm: DeepSeekClient, persona: str, min_interval: float = 1.6):
        self.osc, self.llm, self.persona, self.min_interval = osc, llm, persona, min_interval
        self.queue: deque[str] = deque(maxlen=10)
        self.history: deque[dict] = deque(maxlen=16)
        self._last_sent = 0.0
        self.on_say: list = []           # e.g. VoiceIO.say -> also speak it aloud

    def say(self, text: str) -> None:
        for cb in self.on_say:
            cb(text)
        for part in split_chat(sanitize(text)):
            self.queue.append(part)

    def flush(self, now: float | None = None) -> None:
        now = time.monotonic() if now is None else now
        if self.queue and now - self._last_sent >= self.min_interval:
            self.osc.chatbox(self.queue.popleft())
            self._last_sent = now

    async def reply(self, speaker: str, text: str, context: str = "") -> str | None:
        self.history.append({"role": "user", "content": f"{speaker}: {text}"})
        msgs = [{"role": "system", "content": self.persona +
                 " 回复不超过60个字。" + (f"\n当前情况：{context}" if context else "")}, *self.history]
        self.osc.typing(True)
        try:
            ans = await self.llm.chat(msgs, max_tokens=120)
        except LLMError as e:
            log.warning("chat failed: %s", e)
            return None
        finally:
            self.osc.typing(False)
        self.history.append({"role": "assistant", "content": ans})
        self.say(ans)
        return ans

    async def run(self, bb, plugin_summary) -> None:
        while True:
            self.flush()
            if bb.heard:
                speaker, text = bb.heard.pop(0)
                asyncio.create_task(self.reply(speaker, text, plugin_summary()))
            await asyncio.sleep(0.2)
