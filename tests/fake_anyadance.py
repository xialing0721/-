"""A stand-in for the AnyaDance SteamVR driver, implementing the validation rules from its docs/protocol.md:
UDP JSON on 127.0.0.1:<port>, version 1, < 8192 bytes, >= 1 valid recognised device, |pos| <= 30,
quaternion squared length 0.5..1.5, HMD Y clamped 0..25, inputs only applied with a valid matching device.
It also multicasts `command_processed` reports like the real driver."""
import json
import math
import socket
import threading

DEVICES = {"hmd", "left_controller", "right_controller", "hip", "left_foot", "right_foot"}
INPUT_BOOL = {"trigger_click", "menu_click", "system_click", "a_click", "b_click", "grip_click"}
INPUT_NUM = {"trigger_value", "grip_value", "joystick_x", "joystick_y", "trackpad_x", "trackpad_y"}
FINGERS = {"thumb", "index", "middle", "ring", "pinky"}


def finite(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def validate_device(d):
    if not isinstance(d, dict) or not isinstance(d.get("valid"), bool) or not isinstance(d.get("connected"), bool):
        return "missing valid/connected"
    pose = d.get("pose")
    if not isinstance(pose, dict):
        return "missing pose"
    p, q = pose.get("position"), pose.get("rotation_xyzw")
    if not (isinstance(p, list) and len(p) == 3 and all(finite(x) for x in p)):
        return "bad position"
    if any(abs(x) > 30.0 for x in p):
        return "position out of range"
    if not (isinstance(q, list) and len(q) == 4 and all(finite(x) for x in q)):
        return "bad quaternion"
    if not 0.5 <= sum(x * x for x in q) <= 1.5:
        return "quaternion length"
    return None


class FakeAnyaDance:
    def __init__(self, log_group="239.255.39.71", log_port=39571, report=True):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.settimeout(0.2)
        self.port = self.sock.getsockname()[1]
        self.frames, self.rejected, self.errors = [], 0, []
        self.state = {}                       # device -> latest pose
        self.inputs = {}
        self.log_dst = (log_group, log_port)
        self.report = report
        self.seq = 0
        self.tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.tx.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_IF, socket.inet_aton("127.0.0.1"))
        self.tx.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 0)
        self._stop = threading.Event()
        threading.Thread(target=self._run, daemon=True).start()

    def process(self, data: bytes):
        if len(data) >= 8192:
            return False, [], [], "too large"
        try:
            msg = json.loads(data.decode("utf-8"))
        except ValueError:
            return False, [], [], "bad json"
        if not isinstance(msg, dict) or msg.get("version") != 1 or not isinstance(msg.get("devices"), dict):
            return False, [], [], "bad shape"
        accepted, clamped = [], []
        for name, d in msg["devices"].items():
            if name not in DEVICES:
                continue
            err = validate_device(d)
            if err:
                self.errors.append(f"{name}: {err}")
                continue
            pos = list(d["pose"]["position"])
            lo = 0.0 if name == "hmd" else -30.0
            if not lo <= pos[1] <= 25.0:
                pos[1] = min(25.0, max(lo, pos[1]))
                clamped.append(name)
            self.state[name] = {"position": pos, "rotation_xyzw": d["pose"]["rotation_xyzw"]}
            accepted.append(name)
        for side, inp in (msg.get("inputs") or {}).items():
            if side not in ("left_controller", "right_controller") or side not in accepted:
                continue
            for k, v in inp.items():
                if k in INPUT_BOOL and not isinstance(v, bool):
                    self.errors.append(f"{side}.{k} not bool")
                elif k in INPUT_NUM and not finite(v):
                    self.errors.append(f"{side}.{k} not number")
                elif k == "finger_bends" and set(v) != FINGERS:
                    self.errors.append(f"{side}.finger_bends incomplete")
            self.inputs[side] = inp
        if not accepted:
            return False, [], [], "no valid devices"
        self.frames.append(msg)
        return True, accepted, clamped, f"accepted {len(accepted)} device entries"

    def _run(self):
        while not self._stop.is_set():
            try:
                data, src = self.sock.recvfrom(65535)
            except socket.timeout:
                continue
            ok, devs, clamped, detail = self.process(data)
            if not ok:
                self.rejected += 1
            if self.report:
                self.seq += 1
                ev = {"version": 1, "event": "command_processed", "sequence": self.seq, "detail": detail,
                      "source": {"host": src[0], "port": src[1]},
                      "command": {"protocol": "pose_frame", "bytes": len(data), "accepted": ok,
                                  "devices": devs, "y_clamped": clamped}}
                self.tx.sendto(json.dumps(ev).encode(), self.log_dst)

    def haptic(self, device="right_controller", amp=0.75):
        self.seq += 1
        ev = {"version": 1, "event": "haptic_vibration", "sequence": self.seq, "detail": "x", "device": device,
              "haptic": {"duration_seconds": 0.1, "frequency_hz": 160.0, "amplitude": amp}}
        self.tx.sendto(json.dumps(ev).encode(), self.log_dst)

    def close(self):
        self._stop.set()
