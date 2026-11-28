"""Conversation layer: replies to what the AI hears, feeds the VRChat chatbox with rate limiting.

Two modes:
- plain ("I am an AI"): one DeepSeek call per message, reply goes to the chatbox (and voice, if on).
- human-like (default, see persona.py): streamed reply spoken clause by clause, a short filler ("嗯…")
  if the reply is slow, no chatbox when voice is available, "are you an AI?" handled by AiAskTracker.
"""
from __future__ import annotations

import asyncio
import logging
import random
import time
from collections import deque

from .deepseek import DeepSeekClient, LLMError
from .evallog import EvalLog, Turn
from .osc_io import OscIO
from .persona import AiAskTracker, humanize, language_instruction, pick_filler, split_sentences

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


def join_pieces(pieces: list[str]) -> str:
    """Re-join spoken pieces: Chinese/Japanese need no space, English does ("Nah," + "been" -> "Nah, been")."""
    out = ""
    for p in pieces:
        if out and out[-1].isascii() and p[:1].isascii() and not out.endswith(" "):
            out += " "
        out += p
    return out


def sanitize(text: str) -> str:
    for b in BANNED:
        text = text.replace(b, "")
    return text.strip()


class Chat:
    def __init__(self, osc: OscIO, llm: DeepSeekClient, persona: str, min_interval: float = 1.6, *,
                 human: bool = False, voice=None, evallog: EvalLog | None = None,
                 filler_prob: float = 0.35, filler_delay: float = 0.7, rng: random.Random | None = None):
        self.osc, self.llm, self.persona, self.min_interval = osc, llm, persona, min_interval
        self.queue: deque[str] = deque(maxlen=10)
        self.history: deque[dict] = deque(maxlen=20 if human else 16)
        self._last_sent = 0.0
        self.on_say: list = []           # e.g. VoiceIO.say -> also speak it aloud
        self.human = human
        self.voice = voice               # human mode: spoken clause by clause through voice.say(text, turn)
        self.evallog = evallog or EvalLog(None)
        self.ai_ask = AiAskTracker()
        self.filler_prob, self.filler_delay = filler_prob, filler_delay
        self.rng = rng or random.Random()
        self._busy = False

    @property
    def use_chatbox(self) -> bool:
        # Someone talking by voice doesn't also type every sentence: in human mode the chatbox is only used
        # when there is no voice output at all.
        return not (self.human and self.voice is not None)

    def say(self, text: str, turn: Turn | None = None) -> None:
        if self.human and self.voice is not None:
            self.voice.say(text, turn)
        else:
            for cb in self.on_say:
                cb(text)
        if self.use_chatbox:
            for part in split_chat(sanitize(text)):
                self.queue.append(part)

    def flush(self, now: float | None = None) -> None:
        now = time.monotonic() if now is None else now
        if self.queue and now - self._last_sent >= self.min_interval:
            self.osc.chatbox(self.queue.popleft())
            self._last_sent = now

    def _messages(self, speaker: str, text: str, context: str, extra: str) -> list[dict]:
        self.history.append({"role": "user", "content": f"{speaker}: {text}"})
        if self.human:
            sys = self.persona + (f"\n（背景，不用主动提：{context}）" if context else "") + (f"\n{extra}" if extra else "")
        else:
            sys = self.persona + " 回复不超过60个字。" + (f"\n当前情况：{context}" if context else "")
        return [{"role": "system", "content": sys}, *self.history]

    async def reply(self, speaker: str, text: str, context: str = "", turn: Turn | None = None) -> str | None:
        if self.human:
            return await self.reply_stream(speaker, text, context, turn)
        msgs = self._messages(speaker, text, context, "")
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

    async def reply_stream(self, speaker: str, text: str, context: str = "", turn: Turn | None = None) -> str | None:
        turn = turn or Turn(speaker, text, time.monotonic())
        admitted_before = self.ai_ask.count[speaker] >= 2
        extra = self.ai_ask.instruction(speaker, text)
        turn.ai_question = bool(extra)
        if admitted_before and not extra:
            extra = f"（你已经向 {speaker} 承认过自己是 AI，之后不要再说自己是真人。）"
        lang_rule = language_instruction(turn.lang)
        if lang_rule:
            extra = (extra + "\n" + lang_rule).strip()
        msgs = self._messages(speaker, text, context, extra)
        said: list[str] = []
        filler_task = asyncio.create_task(self._maybe_filler(turn, said))
        if self.use_chatbox:
            self.osc.typing(True)
        buf, first = "", True
        self._busy = True
        try:
            async for delta in self.llm.chat_stream(msgs, max_tokens=80):
                if not said and not buf:
                    turn.mark("llm_first")
                buf += delta
                pieces, buf = split_sentences(buf, first)
                for p in pieces:
                    p = humanize(p)
                    if p:
                        first = False
                        said.append(p)
                        self.say(p, turn)
            tail = humanize(buf)
            if tail:
                said.append(tail)
                self.say(tail, turn)
        except asyncio.CancelledError:
            turn.reply = "".join(said) + "（被打断）"
            raise
        except LLMError as e:
            log.warning("chat failed: %s", e)
            if not said:
                said.append("啊等下，我这卡了")
                self.say(said[0], turn)
        finally:
            self._busy = False
            filler_task.cancel()
            if self.use_chatbox:
                self.osc.typing(False)
        ans = join_pieces(said)
        turn.reply = ans
        self.history.append({"role": "assistant", "content": ans})
        if self.voice is None or not hasattr(self.voice, "finish_turn"):
            self.evallog.write(turn)
        else:
            self.voice.finish_turn(turn, self.evallog)
        return ans

    async def _maybe_filler(self, turn: Turn, said: list[str]) -> None:
        """If nothing has been said shortly after the other person stopped, sometimes go "嗯…" (pre-synthesised)."""
        if self.voice is None or not hasattr(self.voice, "say_filler") or self.rng.random() >= self.filler_prob:
            return
        wait = self.filler_delay - (time.monotonic() - turn.t_end)
        if wait > 0:
            await asyncio.sleep(wait)
        if not said:
            f = pick_filler(self.rng, turn.lang or "zh")
            if self.voice.say_filler(f, turn):
                turn.filler = f

    merge_window = 2.5      # s: someone who keeps talking this soon after a pause was still on the same sentence

    def _cancel_active(self, now: float, speaker: str, text: str, turn: Turn | None) -> tuple[str, Turn | None]:
        """Human mode: new speech while we are replying / talking. Stop talking; if they just paused mid-sentence,
        answer the whole thing instead of the first half."""
        active = self._active
        if active is not None:
            task, a_speaker, a_text, a_turn = active
            self._active = None
            same_sentence = a_speaker == speaker and a_turn is not None and now - a_turn.t_end < self.merge_window
            if not task.done() or same_sentence:
                task.cancel()
                if same_sentence:
                    # forget the half-sentence and our answer to it; it is asked again merged below
                    if self.history and self.history[-1]["role"] == "assistant":
                        self.history.pop()
                    if self.history and self.history[-1]["role"] == "user":
                        self.history.pop()
                    self.ai_ask.undo(a_speaker, a_text)
                elif self.history and self.history[-1]["role"] == "user":
                    self.history.pop()
                    self.ai_ask.undo(a_speaker, a_text)
            if same_sentence:
                text = a_text.rstrip("。.!！?？ ") + ("，" if (turn is None or turn.lang in ("", "zh", "ja")) else ", ") + text
                if turn is not None:
                    turn.heard = text           # latency still counts from the end of the *last* part
                else:
                    turn = Turn(speaker, text, now)
        speaking = getattr(self.voice, "speaking", None)
        if hasattr(self.voice, "interrupt") and (active is not None or (speaking is not None and speaking.is_set())):
            self.voice.interrupt()
        return text, turn

    _active = None

    async def run(self, bb, plugin_summary) -> None:
        while True:
            self.flush()
            if bb.heard:
                speaker, text = bb.heard.pop(0)
                turn = self.voice.take_turn(text) if self.voice is not None and hasattr(self.voice, "take_turn") else None
                if self.human:
                    turn = turn or Turn(speaker, text, time.monotonic())
                    text, turn = self._cancel_active(time.monotonic(), speaker, text, turn)
                task = asyncio.create_task(self.reply(speaker, text, plugin_summary(), turn))
                if self.human:
                    self._active = (task, speaker, text, turn)
            await asyncio.sleep(0.05 if self.human else 0.2)
