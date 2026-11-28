"""Runtime configuration, read from environment variables (and a local .env file, if present)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ENV_FILE = Path(os.environ.get("VRC_AI_ENV_FILE", Path(__file__).resolve().parent.parent / ".env"))


def load_env_file(path: Path = ENV_FILE) -> dict[str, str]:
    """KEY=VALUE lines; real environment variables win. Written by the Windows setup wizard."""
    values: dict[str, str] = {}
    try:
        text = path.read_text(encoding="utf-8-sig")
    except OSError:
        return values
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        values[k.strip()] = v.strip().strip('"').strip("'")
    for k, v in values.items():
        os.environ.setdefault(k, v)
    return values


load_env_file()


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass
class Config:
    # DeepSeek
    api_key: str = field(default_factory=lambda: _env("DEEPSEEK_API_KEY", ""))
    base_url: str = field(default_factory=lambda: _env("DEEPSEEK_BASE_URL", "https://api.deepseek.com"))
    model: str = field(default_factory=lambda: _env("DEEPSEEK_MODEL", "deepseek-chat"))
    llm_timeout: float = float(_env("DEEPSEEK_TIMEOUT", "8"))
    llm_max_calls_per_min: int = int(_env("DEEPSEEK_MAX_CALLS_PER_MIN", "40"))

    # VRChat OSC
    osc_host: str = _env("VRC_OSC_HOST", "127.0.0.1")
    osc_send_port: int = int(_env("VRC_OSC_SEND_PORT", "9000"))
    osc_recv_port: int = int(_env("VRC_OSC_RECV_PORT", "9001"))

    # Loop rates (seconds)
    reflex_period: float = 0.05
    tactics_period: float = 0.2
    strategy_min_period: float = 2.0
    strategy_max_period: float = 10.0

    # Chatbox
    chat_min_interval: float = 1.6
    persona: str = field(default_factory=lambda: _env(
        "VRC_AI_PERSONA",
        "你是一个在 VRChat 里玩耍的友好 AI 角色，说话简短活泼。"
        "规则：1) 用对方说话的语言回复（对方说英文就全用英文，说日文就用日文）；"
        "2) 第一次和某人说话、或被问到时，说明自己是 AI，其余时候不用每句都提；"
        "3) 被骂时保持友好，不反击。",
    ))

    # Human-like conversation (default ON; --no-human / VRC_AI_HUMAN=0 turns it off). See docs/HUMAN_EVAL_PLAN.md.
    human: bool = _env("VRC_AI_HUMAN", "1") != "0"
    human_persona: str = field(default_factory=lambda: _env("VRC_AI_HUMAN_PERSONA", ""))   # raw prompt, overrides the file
    persona_file: str = _env("VRC_AI_PERSONA_FILE", "")             # "" = personas/default.toml
    filler_prob: float = float(_env("VRC_FILLER_PROB", "0.35"))      # chance of "嗯/啊？" while the reply is cooking
    filler_delay: float = float(_env("VRC_FILLER_DELAY", "0.7"))     # only if nothing was said after this many s
    vad_hangover: float = float(_env("VRC_VAD_HANGOVER", "0.4"))     # silence that ends an utterance (s)
    eval_log_dir: str = _env("VRC_EVAL_LOG_DIR", "eval_logs")         # per-turn latency/transcript logs; "" = off

    # Vision (screen OCR). Calibrate hfov/turn rate/nameplate size for your setup, see README.
    vision: bool = _env("VRC_AI_VISION", "0") == "1"
    hfov_deg: float = float(_env("VRC_HFOV", "90"))
    turn_rate_dps: float = float(_env("VRC_TURN_RATE", "90"))
    nameplate_px_at_1m: float = float(_env("VRC_NAMEPLATE_PX_1M", "60"))
    self_name: str = _env("VRC_SELF_NAME", "")
    capture_monitor: int = int(_env("VRC_CAPTURE_MONITOR", "1"))

    # Voice. Route audio with virtual cables, see README.
    voice: bool = _env("VRC_AI_VOICE", "0") == "1"
    listen_device: str = _env("VRC_LISTEN_DEVICE", "")      # where VRChat's sound comes in, e.g. "CABLE-B Output"
    speak_device: str = _env("VRC_SPEAK_DEVICE", "")        # VRChat's mic input, e.g. "CABLE Input"
    tts: str = _env("VRC_TTS", "edge")                      # edge | pyttsx3 | espeak
    tts_voice: str = _env("VRC_TTS_VOICE", "zh-CN-XiaoxiaoNeural")
    stt_model: str = _env("VRC_STT_MODEL", "small")         # tiny/base/small/medium/large-v3
    stt_lang: str = _env("VRC_STT_LANG", "auto")            # auto = detect zh/en/ja/ko per utterance; or fix e.g. zh

    # VR body through the AnyaDance SteamVR driver (virtual HMD + controllers + trackers)
    vr_body: bool = _env("VRC_AI_VR_BODY", "0") == "1"
    anyadance_port: int = int(_env("ANYADANCE_PORT", "39570"))

    # Use fake OSC / perception (no VRChat needed)
    mock: bool = _env("VRC_AI_MOCK", "0") == "1"
