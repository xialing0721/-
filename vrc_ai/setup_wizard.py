"""First-run wizard (Windows install.bat runs this): asks a few questions and writes .env next to the code.

    python -m vrc_ai.setup_wizard
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request

from .config import ENV_FILE, load_env_file


def ask(prompt: str, default: str = "") -> str:
    hint = f" [{default}]" if default else ""
    try:
        v = input(f"{prompt}{hint}: ").strip()
    except EOFError:
        v = ""
    return v or default


def yes(prompt: str, default: bool = True) -> bool:
    v = ask(prompt + (" (Y/n)" if default else " (y/N)")).lower()
    return default if not v else v.startswith("y") or v.startswith("是")


def check_key(key: str) -> str:
    req = urllib.request.Request("https://api.deepseek.com/user/balance",
                                 headers={"Authorization": f"Bearer {key}"})
    try:
        d = json.loads(urllib.request.urlopen(req, timeout=15).read())
        b = d["balance_infos"][0]
        return f"OK，余额 {b['total_balance']} {b['currency']}"
    except urllib.error.HTTPError as e:
        return f"失败：HTTP {e.code}（密钥不对？应以 sk- 开头）"
    except Exception as e:
        return f"失败：{e}（网络问题？）"


def find_cables() -> tuple[str, str]:
    """Guess VB-Cable devices: (listen device, speak device)."""
    try:
        import sounddevice as sd
        devs = sd.query_devices()
    except Exception:
        return "", ""
    names_in = [d["name"] for d in devs if d["max_input_channels"] > 0]
    names_out = [d["name"] for d in devs if d["max_output_channels"] > 0]
    listen = next((n for n in names_in if "CABLE-B Output" in n), "")
    speak = next((n for n in names_out if n.startswith("CABLE Input")), "")
    return listen, speak


def main() -> None:
    print("=" * 60)
    print(" DeepSeek × VRChat AI —— 初始设置")
    print("=" * 60)
    old = load_env_file()
    env: dict[str, str] = dict(old)

    while True:
        key = ask("\n1) DeepSeek API 密钥（platform.deepseek.com → API keys，以 sk- 开头）",
                  old.get("DEEPSEEK_API_KEY", ""))
        key = key.removeprefix("Bearer ").strip()
        if not key:
            print("   跳过：没有密钥时 AI 只用本地规则玩游戏，不能聊天。")
            break
        print("   检查中…", check_key(key))
        env["DEEPSEEK_API_KEY"] = key
        break

    env["VRC_SELF_NAME"] = ask("\n2) 运行 AI 的 VRChat 账号显示名（避免把自己当成别的玩家）",
                               old.get("VRC_SELF_NAME", ""))

    print("\n3) 要开启哪些功能？")
    env["VRC_AI_VISION"] = "1" if yes("   视觉（截屏识别玩家名牌）", old.get("VRC_AI_VISION", "1") == "1") else "0"
    env["VRC_AI_VOICE"] = "1" if yes("   语音（需要 VB-CABLE 虚拟声卡）", old.get("VRC_AI_VOICE", "0") == "1") else "0"
    env["VRC_AI_VR_BODY"] = "1" if yes("   VR 全身（需要 AnyaDance 驱动 + SteamVR）",
                                       old.get("VRC_AI_VR_BODY", "0") == "1") else "0"

    if env["VRC_AI_VOICE"] == "1":
        listen, speak = find_cables()
        print(f"   自动找到的声卡：听 = {listen or '未找到'}，说 = {speak or '未找到'}")
        env["VRC_LISTEN_DEVICE"] = ask("   AI 从哪个设备听（VRChat 的声音）", old.get("VRC_LISTEN_DEVICE", listen))
        env["VRC_SPEAK_DEVICE"] = ask("   AI 往哪个设备说（VRChat 麦克风）", old.get("VRC_SPEAK_DEVICE", speak))
        env["VRC_STT_MODEL"] = ask("   语音识别模型 base(快)/small(推荐)/medium(准，需显卡)",
                                   old.get("VRC_STT_MODEL", "small"))

    lines = ["# 由 setup_wizard 生成，可以用记事本修改。不要把这个文件发给别人（里面有密钥）。"]
    lines += [f"{k}={v}" for k, v in env.items() if v != ""]
    ENV_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n已保存到 {ENV_FILE}")
    print("下一步：打开 VRChat（私人房间），然后双击 selftest.bat 做实机测试。")


if __name__ == "__main__":
    main()
