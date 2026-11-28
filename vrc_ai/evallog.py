"""Per-turn conversation log for the human-likeness evaluation (docs/HUMAN_EVAL_PLAN.md §4.4).

One JSON line per turn in eval_logs/<date>/<time>.jsonl:
  heard text, guessed speaker, reply, and timings in seconds measured from the end of the other person's speech:
  stt (recognised), llm_first (first reply text), audio_first (AI starts talking), plus filler / interrupted flags.
No audio and no API key is stored.
"""
from __future__ import annotations

import json
import statistics
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Turn:
    speaker: str
    heard: str
    t_end: float                         # monotonic time the other person stopped talking
    stt: float | None = None
    llm_first: float | None = None
    audio_first: float | None = None
    reply: str = ""
    filler: str = ""
    ai_question: bool = False
    lang: str = ""                       # language detected in what they said (reply uses the same)
    raw: str = ""                        # model output before the anti-AI-tone filter
    length_hint: str = ""                # short / normal / long target sampled for this reply
    wall: str = field(default_factory=lambda: time.strftime("%H:%M:%S"))

    def mark(self, what: str) -> None:
        if getattr(self, what) is None:
            setattr(self, what, round(time.monotonic() - self.t_end, 3))


class EvalLog:
    def __init__(self, root: str | Path | None):
        self.path: Path | None = None
        self.turns: list[Turn] = []
        if root:
            d = Path(root) / time.strftime("%Y-%m-%d")
            d.mkdir(parents=True, exist_ok=True)
            self.path = d / (time.strftime("%H%M%S") + ".jsonl")

    def write(self, turn: Turn) -> None:
        self.turns.append(turn)
        if self.path:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({k: v for k, v in asdict(turn).items() if k != "t_end"}, ensure_ascii=False) + "\n")

    def summary(self) -> str:
        lat = sorted(t.audio_first for t in self.turns if t.audio_first is not None)
        if not lat:
            return "没有完整的对话轮次"
        p90 = lat[min(len(lat) - 1, int(len(lat) * 0.9))]
        return (f"{len(lat)} 轮：说完到开口 中位 {statistics.median(lat):.2f}s，P90 {p90:.2f}s；"
                f"用了填充词 {sum(1 for t in self.turns if t.filler)} 次")


def summarize_file(path: str | Path) -> str:
    log = EvalLog(None)
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        d = json.loads(line)
        log.turns.append(Turn(t_end=0, **d))
    return log.summary()
