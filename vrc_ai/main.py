"""Entry point: schedules perception / reflex / tactics / strategy / chat loops.

    python -m vrc_ai.main            # real VRChat (OSC on 127.0.0.1:9000/9001)
    VRC_AI_MOCK=1 python -m vrc_ai.main --seconds 20   # offline simulation
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import time
from pathlib import Path

from .blackboard import Blackboard
from .chat import Chat
from .config import Config
from .deepseek import DeepSeekClient
from .games import PLUGINS, select_plugin
from .intent import Action, Intent
from .osc_io import OscIO
from .perception import MockPerception, Perception
from .reflex import Reflex
from .strategist import Strategist

log = logging.getLogger("vrc_ai")


def make_perception(cfg: Config) -> Perception:
    if cfg.mock:
        return MockPerception()
    if cfg.vision:
        from .perception import ScreenPerception
        from .vision import NameplateConfig
        from .vision.ocr import RapidOcrBackend
        from .vision.screen import ScreenCapture
        return ScreenPerception(
            ScreenCapture(monitor=cfg.capture_monitor), RapidOcrBackend(),
            NameplateConfig(hfov_deg=cfg.hfov_deg, ref_height_px_at_1m=cfg.nameplate_px_at_1m,
                            self_name=cfg.self_name),
            turn_rate_dps=cfg.turn_rate_dps)
    return Perception()


def make_voice(cfg: Config, bb: Blackboard):
    from .voice.audio_io import MicStream, Speaker
    from .voice.stt import WhisperStt
    from .voice.tts import make_tts
    from .voice.voice_io import VoiceIO
    return VoiceIO(MicStream(cfg.listen_device or None), WhisperStt(cfg.stt_model, cfg.stt_lang or None),
                   make_tts(cfg.tts, cfg.tts_voice), Speaker(cfg.speak_device or None), bb,
                   hangover=cfg.vad_hangover if cfg.human else 0.6, human=cfg.human,
                   max_queue=8 if cfg.human else 3)


class Agent:
    def __init__(self, cfg: Config, perception: Perception | None = None, osc: OscIO | None = None,
                 llm: DeepSeekClient | None = None, voice=None, body=None):
        self.cfg = cfg
        self.bb = Blackboard()
        self.osc = osc or OscIO(cfg.osc_host, cfg.osc_send_port, cfg.osc_recv_port, mock=cfg.mock)
        self.perception = perception or make_perception(cfg)
        self.llm = llm or DeepSeekClient(cfg.api_key, cfg.base_url, cfg.model, cfg.llm_timeout,
                                         cfg.llm_max_calls_per_min)
        self.plugins = [P() for P in PLUGINS]
        self.plugin = self.plugins[-1]
        self.intent: Intent = self.plugin.fallback_intent(self.bb)
        self.reflex = Reflex()
        self.strategist = Strategist(self.llm, cfg.strategy_min_period, cfg.strategy_max_period)
        from .evallog import EvalLog
        from .persona import DEFAULT_PERSONA_FILE, SelfFacts, build_persona, load_profile
        self.evallog = EvalLog(cfg.eval_log_dir if cfg.human else None)
        persona, facts = cfg.persona, None
        if cfg.human:
            pfile = Path(cfg.persona_file) if cfg.persona_file else DEFAULT_PERSONA_FILE
            persona = cfg.human_persona or build_persona(load_profile(pfile), cfg.self_name)
            facts = SelfFacts(pfile.with_suffix(".facts.json") if cfg.eval_log_dir else None)
        self.chat = Chat(self.osc, self.llm, persona, cfg.chat_min_interval, human=cfg.human, evallog=self.evallog,
                         filler_prob=cfg.filler_prob, filler_delay=cfg.filler_delay, self_facts=facts)
        self.action = Action.stop()
        self.last_tick = time.monotonic()
        self.clock = 0.0          # control-loop time, advances by dt (same in live and simulated runs)
        self.osc.on_message(lambda a, v: self.perception.on_osc(self.bb, a, v))
        self.body = body if body is not None else (self._make_body() if cfg.vr_body else None)
        self.driver_log = None
        self._pending_gesture: str | None = None
        if self.body and hasattr(self.perception, "yaw_source"):
            self.perception.yaw_source = lambda: self.body.head_yaw
        self.voice = voice if voice is not None else (make_voice(cfg, self.bb) if cfg.voice else None)
        if self.voice:
            self.chat.on_say.append(self.voice.say)
            if cfg.human:
                self.chat.voice = self.voice

    def _make_body(self):
        from .vr_body import VRBody
        return VRBody(port=self.cfg.anyadance_port, turn_rate_dps=self.cfg.turn_rate_dps)

    def auto_gaze(self, out: Action) -> Action:
        """VR body: look at the nearest player in front of us (bearing is relative to the current view)."""
        if out.look is not None or not self.body:
            return out
        p = self.bb.nearest("player")
        look = 0.0
        if p and p.distance < 8 and abs(p.bearing) < 60:
            look = self.body.state.look_yaw + p.bearing
        out.look = look
        return out

    # ---- one control tick (perception + reflex + tactics) ----
    def control_tick(self, dt: float, run_tactics: bool) -> Action:
        self.clock += dt
        self.perception.update(self.bb, dt)
        for plug in self.plugins:
            plug.update_state(self.bb)
        p = select_plugin(self.bb, self.plugins)
        if p is not self.plugin:
            log.info("game switched: %s -> %s", self.plugin.name, p.name)
            self.plugin = p
            self.intent = p.fallback_intent(self.bb)
            self.bb.push_event(f"game_changed:{p.name}")
        if run_tactics:
            self.action = self.plugin.tick(self.bb, self.intent, self.cfg.tactics_period)
        override = self.reflex.check(self.bb, self.action, now=self.clock)
        out = override or self.action
        if self._pending_gesture and not out.gesture:
            out = Action(**{**out.__dict__, "gesture": self._pending_gesture})
            self._pending_gesture = None
        if self.body:
            self.body.apply(self.auto_gaze(out))
        else:
            self.osc.apply(out)
        self.perception.last_action = out
        self.last_tick = time.monotonic()
        return out

    def chat_context(self) -> str:
        """What the conversation layer should know: which game, what we're doing right now, what we see."""
        return (f"正在玩：{self.plugin.name}（{self.plugin.rules[:80]}）；我现在的行动：{self.intent.name}；"
                f"状态：{json.dumps(self.plugin.summarize(self.bb), ensure_ascii=False)[:400]}")

    async def control_loop(self) -> None:
        n_per_tactic = max(1, round(self.cfg.tactics_period / self.cfg.reflex_period))
        i = 0
        while True:
            self.control_tick(self.cfg.reflex_period, i % n_per_tactic == 0)
            i += 1
            await asyncio.sleep(self.cfg.reflex_period)

    async def strategy_loop(self) -> None:
        while True:
            now = time.monotonic()
            if self.strategist.should_think(self.bb, self.intent, now):
                new = await self.strategist.think(self.bb, self.plugin, self.intent)
                if new.name != self.intent.name or new.args != self.intent.args:
                    log.info("intent: %s -> %s %s [%s]", self.intent.name, new.name, new.args, new.source)
                self.intent = new
                if new.say:
                    if self.cfg.human:
                        from .persona import humanize
                        if not self.chat._busy and humanize(new.say):
                            self.chat.say(humanize(new.say))
                    else:
                        self.chat.say(new.say)
                if new.gesture:
                    self._pending_gesture = new.gesture
            await asyncio.sleep(0.25)

    async def watchdog(self) -> None:
        while True:
            await asyncio.sleep(0.5)
            if time.monotonic() - self.last_tick > 1.0:
                log.error("control loop stalled, releasing inputs")
                self.osc.release_all()
                if self.body:
                    self.body.release_all()

    async def run(self, seconds: float | None = None) -> None:
        await self.osc.start_server()
        if hasattr(self.perception, "start"):
            self.perception.start()
        if self.body:
            self.body.start()
            from .vr_body import DriverLog
            try:
                self.driver_log = DriverLog()
                self.driver_log.start()
            except OSError as e:
                log.warning("AnyaDance log listener unavailable: %s", e)
        coros = [self.control_loop(), self.strategy_loop(), self.watchdog(),
                 self.chat.run(self.bb, self.chat_context)]
        if self.voice:
            coros.append(self.voice.run())
        tasks = [asyncio.create_task(c) for c in coros]
        await asyncio.sleep(0)                       # let voice set up its queue before the greeting
        if not self.cfg.human:
            self.chat.say("你好～我是 AI 控制的角色 (DeepSeek)")
        try:
            if seconds:
                await asyncio.sleep(seconds)
            else:
                await asyncio.gather(*tasks)
        finally:
            for t in tasks:
                t.cancel()
            if self.voice:
                self.voice.stop()
            if self.body:
                self.body.stop()
            if self.driver_log:
                self.driver_log.stop()
            if hasattr(self.perception, "stop"):
                self.perception.stop()
            self.osc.close()
            if self.cfg.human and self.evallog.turns:
                log.info("对话延迟：%s（日志 %s）", self.evallog.summary(), self.evallog.path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=None, help="stop after N seconds")
    ap.add_argument("--mock", action="store_true", help="offline simulation, no VRChat needed")
    ap.add_argument("--vision", action="store_true", help="read players from the screen (OCR nameplates)")
    ap.add_argument("--voice", action="store_true", help="listen (Whisper) and speak (TTS) via audio devices")
    ap.add_argument("--vr-body", action="store_true", help="drive a full VR body through the AnyaDance driver")
    ap.add_argument("--no-human", action="store_true", help="turn off the human-like persona (say it is an AI)")
    ap.add_argument("--list-audio", action="store_true", help="print audio devices and exit")
    ap.add_argument("--tag", action="store_true", help="(mock) start a tag game where player0 is the tagger")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = Config()
    cfg.mock = cfg.mock or args.mock
    cfg.vision = cfg.vision or args.vision
    cfg.voice = cfg.voice or args.voice
    cfg.vr_body = cfg.vr_body or args.vr_body
    cfg.human = cfg.human and not args.no_human
    if cfg.human:
        log.warning("拟人模式已开启：角色不会主动说自己是 AI（被认真问两次会承认）。"
                    "请口头告诉在场的人这是 AI；关闭用 --no-human 或 .env 里 VRC_AI_HUMAN=0")
    if args.list_audio:
        import sounddevice as sd
        print(sd.query_devices())
        return
    agent = Agent(cfg)
    if args.tag:
        agent.bb.game_state.update(tag_active=True, tagger="player0")
    try:
        asyncio.run(agent.run(args.seconds))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
