"""Minimal async DeepSeek (OpenAI-compatible) client using only the standard library."""
from __future__ import annotations

import asyncio
import json
import logging
import time
import urllib.error
import urllib.request
from collections import deque

log = logging.getLogger(__name__)


class LLMError(RuntimeError):
    pass


class DeepSeekClient:
    def __init__(self, api_key: str, base_url: str, model: str, timeout: float = 8.0, max_calls_per_min: int = 20):
        self.api_key, self.base_url, self.model = api_key, base_url.rstrip("/"), model
        self.timeout = timeout
        self.max_calls_per_min = max_calls_per_min
        self._calls: deque[float] = deque()
        self.stats = {"calls": 0, "errors": 0, "prompt_tokens": 0, "completion_tokens": 0,
                      "cache_hit_tokens": 0, "latencies": []}

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    LOW_SHARE = 0.6     # background calls (game strategy, fact memory) may use at most this share of the budget

    def _rate_ok(self, priority: str = "high") -> bool:
        """Local per-minute budget. "low" calls stop at LOW_SHARE so a busy room never starves the conversation."""
        now = time.monotonic()
        while self._calls and now - self._calls[0] > 60:
            self._calls.popleft()
        cap = self.max_calls_per_min if priority == "high" else int(self.max_calls_per_min * self.LOW_SHARE)
        return len(self._calls) < cap

    async def _acquire(self, priority: str) -> None:
        """Take a slot; a conversation reply waits up to 1.5 s for one instead of failing outright."""
        deadline = time.monotonic() + (1.5 if priority == "high" else 0.0)
        while not self._rate_ok(priority):
            if time.monotonic() >= deadline:
                raise LLMError(f"rate limited (local, {priority} priority)")
            await asyncio.sleep(0.1)
        self._calls.append(time.monotonic())

    def _post(self, payload: dict) -> dict:
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())

    async def chat(self, messages: list[dict], *, json_mode: bool = False,
                   temperature: float = 0.7, max_tokens: int = 300, priority: str = "high") -> str:
        if not self.available:
            raise LLMError("DEEPSEEK_API_KEY not set")
        await self._acquire(priority)
        payload = {"model": self.model, "messages": messages,
                   "temperature": temperature, "max_tokens": max_tokens}
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        t0 = time.monotonic()
        self.stats["calls"] += 1
        try:
            data = await asyncio.wait_for(asyncio.to_thread(self._post, payload), self.timeout + 1)
            content = data["choices"][0]["message"]["content"] or ""
        except urllib.error.HTTPError as e:
            self.stats["errors"] += 1
            body = e.read()[:300].decode(errors="replace")
            raise LLMError(f"HTTP {e.code}: {body}") from e
        except Exception as e:  # network, timeout, bad JSON
            self.stats["errors"] += 1
            raise LLMError(str(e) or type(e).__name__) from e
        self.stats["latencies"].append(time.monotonic() - t0)
        u = data.get("usage") or {}
        self.stats["prompt_tokens"] += u.get("prompt_tokens", 0)
        self.stats["completion_tokens"] += u.get("completion_tokens", 0)
        self.stats["cache_hit_tokens"] += u.get("prompt_cache_hit_tokens", 0)
        return content

    async def chat_stream(self, messages: list[dict], *, temperature: float = 0.8, max_tokens: int = 120,
                          priority: str = "high"):
        """Async generator of text deltas (server-sent events). Lets speech start on the first clause."""
        if not self.available:
            raise LLMError("DEEPSEEK_API_KEY not set")
        await self._acquire(priority)
        self.stats["calls"] += 1
        payload = {"model": self.model, "messages": messages, "temperature": temperature,
                   "max_tokens": max_tokens, "stream": True}
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()
        DONE = object()
        t0 = time.monotonic()

        def worker() -> None:
            req = urllib.request.Request(
                f"{self.base_url}/chat/completions", data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}",
                         "Accept": "text/event-stream"})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    for raw in r:
                        line = raw.decode("utf-8", "replace").strip()
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            break
                        try:
                            delta = json.loads(data)["choices"][0]["delta"].get("content") or ""
                        except (json.JSONDecodeError, KeyError, IndexError):
                            continue
                        if delta:
                            loop.call_soon_threadsafe(q.put_nowait, delta)
            except urllib.error.HTTPError as e:
                loop.call_soon_threadsafe(q.put_nowait, LLMError(f"HTTP {e.code}: {e.read()[:300].decode(errors='replace')}"))
            except Exception as e:
                loop.call_soon_threadsafe(q.put_nowait, LLMError(str(e) or type(e).__name__))
            finally:
                loop.call_soon_threadsafe(q.put_nowait, DONE)

        asyncio.get_running_loop().run_in_executor(None, worker)
        first = True
        while True:
            try:
                item = await asyncio.wait_for(q.get(), self.timeout + 1)
            except asyncio.TimeoutError as e:
                self.stats["errors"] += 1
                raise LLMError("stream timeout") from e
            if item is DONE:
                break
            if isinstance(item, LLMError):
                self.stats["errors"] += 1
                raise item
            if first:
                self.stats["latencies"].append(time.monotonic() - t0)
                first = False
            yield item

    async def chat_json(self, messages: list[dict], **kw) -> dict:
        text = await self.chat(messages, json_mode=True, **kw)
        try:
            return json.loads(text)
        except json.JSONDecodeError as e:
            raise LLMError(f"bad json: {text[:100]}") from e
