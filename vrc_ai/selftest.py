"""Hands-on hardware self-test (Windows selftest.bat runs this). Writes selftest_report.txt to send back.

    python -m vrc_ai.selftest            # interactive
    python -m vrc_ai.selftest --yes      # answer "yes" to every question (unattended)
    python -m vrc_ai.selftest --only deepseek osc

Steps: environment, DeepSeek, VRChat OSC (chatbox / move / avatar params), audio devices + TTS + STT,
screen capture + OCR, AnyaDance driver. The report never contains the API key.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import socket
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPORT = Path(os.environ.get("VRC_AI_SELFTEST_REPORT", ROOT / "selftest_report.txt"))
LINES: list[str] = []
SUMMARY: list[tuple[str, str, str]] = []
AUTO_YES = False


def say(msg: str = "") -> None:
    print(msg)
    LINES.append(msg)


def result(step: str, status: str, detail: str = "") -> None:
    icon = {"PASS": "✅", "FAIL": "❌", "SKIP": "⏭️", "WARN": "⚠️"}[status]
    say(f"  {icon} {status} {detail}")
    SUMMARY.append((step, status, detail))


def confirm(q: str) -> bool:
    if AUTO_YES:
        say(f"  ? {q} -> (auto) y")
        return True
    try:
        a = input(f"  ? {q} (y/n): ").strip().lower()
    except EOFError:
        a = ""
    LINES.append(f"  ? {q} -> {a}")
    return a.startswith("y") or a.startswith("是")


def header(title: str) -> None:
    say("")
    say(f"=== {title} ===")


def process_running(*names: str) -> list[str]:
    try:
        if os.name == "nt":
            import subprocess
            out = subprocess.run(["tasklist"], capture_output=True, text=True, errors="replace").stdout.lower()
        else:
            import subprocess
            out = subprocess.run(["ps", "-A"], capture_output=True, text=True).stdout.lower()
    except Exception:
        return []
    return [n for n in names if n.lower() in out]


# ------------------------------------------------------------------ steps
def step_env() -> None:
    header("1. 环境")
    say(f"  系统 {platform.platform()}，Python {sys.version.split()[0]}")
    missing = []
    mods = ["pythonosc", "numpy", "cv2", "mss", "rapidocr_onnxruntime", "sounddevice", "faster_whisper",
            "edge_tts", "miniaudio"] + (["pyaudiowpatch"] if os.name == "nt" else [])
    for mod in mods:
        try:
            __import__(mod)
        except Exception as e:
            missing.append(f"{mod}({type(e).__name__})")
    if missing:
        result("env", "WARN", "缺少：" + ", ".join(missing) + " —— 重新运行 install.bat")
    else:
        result("env", "PASS", "依赖齐全")
    from .config import Config
    cfg = Config()
    say(f"  配置：视觉={cfg.vision} 语音={cfg.voice} VR全身={cfg.vr_body} 模型={cfg.model} "
        f"自己的名字={'已设置' if cfg.self_name else '未设置'}")


def step_deepseek() -> None:
    header("2. DeepSeek")
    from .config import Config
    from .deepseek import DeepSeekClient, LLMError
    cfg = Config()
    if not cfg.api_key:
        result("deepseek", "SKIP", "没有密钥（运行 install.bat 填写）")
        return
    llm = DeepSeekClient(cfg.api_key, cfg.base_url, cfg.model, timeout=15)
    try:
        t = time.monotonic()
        ans = asyncio.run(llm.chat([{"role": "user", "content": "用一句话打个招呼"}], max_tokens=40))
        result("deepseek", "PASS", f"{time.monotonic() - t:.2f}s 回复：{ans[:40]}")
    except LLMError as e:
        result("deepseek", "FAIL", str(e)[:200])


def step_osc() -> None:
    header("3. VRChat OSC（聊天框 / 移动 / 参数回传）")
    from pythonosc.dispatcher import Dispatcher
    from pythonosc.osc_server import ThreadingOSCUDPServer

    from .config import Config
    from .intent import Action
    from .osc_io import OscIO
    cfg = Config()
    if not process_running("VRChat.exe", "vrchat"):
        say("  没检测到 VRChat 进程。请先进入 VRChat（建议私人房间），并在 Action Menu → Options → OSC 里启用。")
        if not confirm("VRChat 已经打开了吗？"):
            result("osc", "SKIP", "VRChat 未运行")
            return
    received: dict[str, object] = {}
    try:
        d = Dispatcher()
        d.set_default_handler(lambda addr, *a: received.__setitem__(addr, a[0] if a else None))
        srv = ThreadingOSCUDPServer(("127.0.0.1", cfg.osc_recv_port), d)
        import threading
        threading.Thread(target=srv.serve_forever, daemon=True).start()
    except OSError as e:
        srv = None
        say(f"  无法监听端口 {cfg.osc_recv_port}（{e}）：可能有其他 OSC 程序占用。")
    osc = OscIO(cfg.osc_host, cfg.osc_send_port, cfg.osc_recv_port)
    osc.chatbox("🤖 AI 自检中…（OSC 测试）")
    time.sleep(1.0)
    chat_ok = confirm("VRChat 里头顶出现了聊天框文字「AI 自检中…」吗？")
    result("osc.chatbox", "PASS" if chat_ok else "FAIL",
           "" if chat_ok else "检查 OSC 是否启用；或删除 %LOCALAPPDATA%Low\\VRChat\\VRChat\\OSC 后重启 VRChat")
    say("  接下来角色会：前进 1 秒 → 右转 1 秒 → 跳一下。")
    if confirm("周围安全，可以动吗？"):
        for a, dur in [(Action(forward=1), 1.0), (Action(turn=1), 1.0), (Action(jump=True), 0.2), (Action(), 0.3)]:
            end = time.monotonic() + dur
            while time.monotonic() < end:
                osc.apply(a)
                time.sleep(0.05)
        osc.release_all()
        move_ok = confirm("角色前进、转身、跳了吗？")
        result("osc.move", "PASS" if move_ok else "FAIL", "" if move_ok else "检查 VRChat 窗口是否在前台/未打开菜单")
    else:
        result("osc.move", "SKIP")
    time.sleep(0.5)
    if srv:
        params = sorted(k.rsplit("/", 1)[-1] for k in received if k.startswith("/avatar/parameters/"))
        has_vel = any(p in params for p in ("VelocityX", "VelocityZ"))
        say(f"  收到 Avatar 参数 {len(params)} 个：{', '.join(params[:15])}{' …' if len(params) > 15 else ''}")
        result("osc.feedback", "PASS" if params else "WARN",
               ("有速度参数，防卡死可用" if has_vel else "没有速度参数，防卡死会自动关闭") if params
               else "没收到回传（端口 9001 被占用或 OSC 未启用）")
        result("osc.killswitch", "PASS" if "AI_Enabled" in params else "WARN",
               "" if "AI_Enabled" in params else "Avatar 上没有 AI_Enabled 开关参数（可选，推荐加）")
        srv.shutdown()
        srv.server_close()


def step_audio() -> None:
    header("4. 声卡 / 语音")
    try:
        import sounddevice as sd
        devs = sd.query_devices()
    except Exception as e:
        result("audio", "FAIL", f"sounddevice 不可用：{e}")
        return
    from .config import Config
    cfg = Config()
    cables = [d["name"] for d in devs if "CABLE" in d["name"].upper()]
    say(f"  找到虚拟声卡：{sorted(set(cables)) or '无'}")
    if not cables and not cfg.speak_device:
        result("audio.cable", "WARN", "没装 VB-CABLE、也没设置 VRC_SPEAK_DEVICE：AI 说话需要一条虚拟线（见 README 语音接线）")
    from .voice.audio_io import LOOPBACK_PREFIX, Speaker, find_device, is_loopback
    try:
        find_device(cfg.speak_device or None, "output")
        find_device(cfg.listen_device or None, "input")
        result("audio.devices", "PASS", f"说={cfg.speak_device or '默认'}，听={cfg.listen_device or '默认'}")
    except ValueError as e:
        result("audio.devices", "FAIL", str(e)[:300])
        return
    # TTS -> default speakers first so the user can hear it
    from .voice.tts import make_tts
    try:
        audio, sr = asyncio.run(make_tts(cfg.tts, cfg.tts_voice).synth("你好，我是AI，语音测试。"))
        # Preview on the headphones the AI listens to (loopback:<name>), else the system default device.
        preview = cfg.listen_device[len(LOOPBACK_PREFIX):].strip() if is_loopback(cfg.listen_device) else ""
        try:
            Speaker(preview or None).play(audio, sr)
        except ValueError:
            preview = ""
            Speaker(None).play(audio, sr)
        ok = confirm(f"从{preview or '系统默认播放设备'}听到「你好，我是AI，语音测试」了吗？")
        result("audio.tts", "PASS" if ok else "FAIL", f"{cfg.tts} 合成 {len(audio) / sr:.1f}s")
        if ok and cfg.speak_device:
            Speaker(cfg.speak_device).play(audio, sr)
            say("  已向 VRChat 麦克风设备播放同一句话（在 VRChat 里应看到自己的麦克风图标亮起）。")
    except Exception as e:
        result("audio.tts", "FAIL", f"{type(e).__name__}: {e}"[:200])
    if not cfg.voice:
        result("audio.stt", "SKIP", "语音未开启")
        return
    say("  接下来 6 秒请让朋友在 VRChat 里对你说一句话（或在 VRChat 里播放声音）。")
    if not confirm("准备好了吗？"):
        result("audio.stt", "SKIP")
        return
    import numpy as np
    from .voice.audio_io import MicStream
    from .voice.stt import WhisperStt
    mic = MicStream(cfg.listen_device or None)
    mic.start()
    chunks, end = [], time.monotonic() + 6
    for f in mic.frames():
        if f is not None:
            chunks.append(f)
        if time.monotonic() > end:
            break
    mic.stop()
    audio = np.concatenate(chunks) if chunks else np.zeros(1, np.float32)
    level = float(np.sqrt(np.mean(audio ** 2)))
    say(f"  录到 {len(audio) / 16000:.1f}s，音量 RMS={level:.4f}")
    if level < 0.002:
        hint = (f"{cfg.listen_device} 上几乎没有声音：确认 VRChat 从这副耳机出声，并且测试时有人在说话"
                if is_loopback(cfg.listen_device) else "几乎没有声音：检查 VRChat 的输出设备是否设为 CABLE-B Input")
        result("audio.stt", "FAIL", hint)
        return
    say("  识别中（第一次会下载模型，可能要几分钟）…")
    text = WhisperStt(cfg.stt_model, cfg.stt_lang or None).transcribe(audio)
    result("audio.stt", "PASS" if text else "WARN", f"识别结果：{text or '（没听清）'}")


def step_vision() -> None:
    header("5. 截屏识别")
    try:
        from .config import Config
        from .vision import NameplateConfig, nameplates_to_entities
        from .vision.ocr import RapidOcrBackend
        from .vision.screen import ScreenCapture
        cfg = Config()
        cap = ScreenCapture(monitor=cfg.capture_monitor)
        ocr = RapidOcrBackend()
        ocr.read(cap.grab())                                   # warm-up: model load / GPU init not counted
        t = time.monotonic()
        img = cap.grab()
        boxes = ocr.read(img)
        h, w = img.shape[:2]
        say(f"  截取：{cap.source}，OCR：{'GPU (DirectML)' if ocr.gpu else 'CPU'}")
        if cap.window is None and os.name == "nt":
            say("  ⚠ 没找到 VRChat 窗口，截的是整个屏幕；请先打开 VRChat（不要最小化）")
        ents = nameplates_to_entities(boxes, w, h, NameplateConfig(hfov_deg=cfg.hfov_deg, min_score=0.5,
                                                                    ref_height_px_at_1m=cfg.nameplate_px_at_1m,
                                                                    self_name=cfg.self_name))
        dt = time.monotonic() - t
        say(f"  截图 {w}x{h}，识别 {dt:.2f}s，文字块 {len(boxes)} 个")
        for e in ents[:10]:
            say(f"    玩家 {e['name']}: 方向 {e['bearing']:+.0f}°, 距离约 {e['distance']:.1f}m")
        try:
            import cv2
            out = img[:, :, ::-1].copy()
            for b in boxes:
                cv2.rectangle(out, (int(b.x0), int(b.y0)), (int(b.x1), int(b.y1)), (0, 255, 0), 2)
            cv2.imwrite(str(ROOT / "selftest_screen.png"), out)
            say("  标注截图已保存：selftest_screen.png（不会自动上传）")
        except Exception:
            pass
        result("vision", "PASS" if ents else "WARN",
               f"识别到 {len(ents)} 个玩家" if ents else "没识别到玩家名牌：让朋友站在你面前再试，或检查名牌是否开启")
        result("vision.speed", "PASS" if dt < 1.5 else "WARN", f"{dt:.2f}s/帧")
    except Exception as e:
        result("vision", "FAIL", f"{type(e).__name__}: {e}"[:200])


def step_anyadance() -> None:
    header("6. AnyaDance VR 全身")
    from .config import Config
    from .intent import Action
    from .vr_body import DriverLog, VRBody
    cfg = Config()
    running = process_running("vrserver.exe", "vrmonitor.exe", "vrserver")
    say(f"  SteamVR：{'运行中' if running else '未检测到'}；AnyaDance.exe："
        f"{'运行中（请关闭它，否则会抢控制权）' if process_running('AnyaDance.exe') else '未运行（正确）'}")
    if not running and not confirm("SteamVR 和 AnyaDance 驱动已经启动了吗？"):
        result("anyadance", "SKIP", "SteamVR 未运行")
        return
    try:
        logl = DriverLog()
        logl.start()
    except OSError as e:
        logl = None
        say(f"  无法监听驱动日志（{e}）")
    body = VRBody(port=cfg.anyadance_port)
    time.sleep(0.3)
    body.start()
    say("  发送 3 秒挥手 + 2 秒点头…")
    body.apply(Action(gesture="wave"))
    time.sleep(3)
    body.apply(Action(gesture="nod"))
    time.sleep(2)
    body.stop()
    time.sleep(0.5)
    if logl:
        logl.stop()
        say(f"  发送 {body.frames_sent} 帧；驱动报告：接受 {logl.accepted}，拒绝 {logl.rejected}；{logl.last_detail}")
        if logl.accepted:
            result("anyadance.driver", "PASS" if not logl.rejected else "WARN", "驱动收到并接受了姿态帧")
        else:
            result("anyadance.driver", "FAIL", "驱动没有回报：确认已 Register Driver 并重启 SteamVR")
    ok = confirm("在 VR 视角/镜子里看到 Avatar 挥手和点头了吗？")
    result("anyadance.visual", "PASS" if ok else "FAIL", "" if ok else "姿势参数可能需要按 Avatar 调整")


STEPS = {"env": step_env, "deepseek": step_deepseek, "osc": step_osc, "audio": step_audio,
         "vision": step_vision, "anyadance": step_anyadance}


def main() -> None:
    global AUTO_YES
    ap = argparse.ArgumentParser()
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--only", nargs="*", choices=list(STEPS))
    args = ap.parse_args()
    AUTO_YES = args.yes
    say(f"DeepSeek × VRChat AI 实机自检  {time.strftime('%Y-%m-%d %H:%M:%S')}  主机 {socket.gethostname()[:3]}***")
    for name in args.only or list(STEPS):
        if name == "anyadance":
            from .config import Config
            if not Config().vr_body and not args.only and not confirm("要测试 AnyaDance VR 全身吗？"):
                result("anyadance", "SKIP", "未选择")
                continue
        try:
            STEPS[name]()
        except KeyboardInterrupt:
            result(name, "SKIP", "用户中断")
        except Exception as e:
            result(name, "FAIL", f"{type(e).__name__}: {e}")
            LINES.append(traceback.format_exc())
    say("")
    say("=== 汇总 ===")
    for step, status, detail in SUMMARY:
        say(f"  {status:4} {step:18} {detail}")
    text = "\n".join(LINES) + "\n"
    from .config import Config
    key = Config().api_key
    if key:
        text = text.replace(key, "sk-***")
    REPORT.write_text(text, encoding="utf-8")
    print(f"\n报告已保存：{REPORT}\n把这个文件的内容发给 Claude 即可（里面没有密钥）。")


if __name__ == "__main__":
    main()
