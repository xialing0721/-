"""VR body for the AI through the AnyaDance SteamVR driver.

AnyaDance (https://github.com/anyapipira/AnyaDance, Apache-2.0, part of Project Anya by Pipira) exposes six
virtual devices — HMD, two Index-style controllers, hip and two foot trackers — and accepts pose frames as
UDP JSON on 127.0.0.1:39570. This module is an independent Python client for that protocol:

* locomotion   -> left thumbstick (move), whole-rig yaw (turn, independent of VRChat's snap-turn setting),
                  right A button (jump)
* gestures     -> procedural poses for head / hands / fingers: wave, nod, shake, point, clap, thumbs_up, dance
* idle life    -> breathing, small sway, head looks at the nearest player
* telemetry    -> optional listener on the driver's multicast log (239.255.39.71:39571) to confirm frames
                  are accepted

Coordinates follow the driver: metres, +X right, +Y up, -Z forward, quaternions XYZW.
Pose constants are starting points: tune them in-game for your avatar's proportions.
"""
from __future__ import annotations

import json
import logging
import math
import socket
import struct
import threading
import time
from dataclasses import dataclass, field

from .intent import Action

log = logging.getLogger(__name__)

DEVICES = ("hmd", "left_controller", "right_controller", "hip", "left_foot", "right_foot")
POS_LIMIT = 30.0
HMD_Y_RANGE = (0.0, 25.0)
MAX_DATAGRAM = 8192


# ------------------------------------------------------------------ math
def quat_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz)


def quat_axis(axis, deg):
    h = math.radians(deg) / 2
    s = math.sin(h)
    return (axis[0] * s, axis[1] * s, axis[2] * s, math.cos(h))


def quat_euler(yaw=0.0, pitch=0.0, roll=0.0):
    """Degrees. yaw + = turn right, pitch + = look up, roll + = tilt right (driver space, -Z forward)."""
    q = quat_axis((0, 1, 0), -yaw)
    q = quat_mul(q, quat_axis((1, 0, 0), pitch))
    return quat_mul(q, quat_axis((0, 0, 1), -roll))


def rotate_y(v, yaw_deg):
    """Rotate a vector about +Y so that body-local -Z points along `yaw_deg` (+ = right)."""
    t = math.radians(-yaw_deg)
    c, s = math.cos(t), math.sin(t)
    x, y, z = v
    return (c * x + s * z, y, -s * x + c * z)


def lerp(a, b, t):
    return tuple(x + (y - x) * t for x, y in zip(a, b))


# ------------------------------------------------------------------ poses (body-local, HMD at origin height)
# Controller rotations from AnyaDance's canonical T-pose; arms-down is that rolled/pitched toward the floor.
ROT_L_T = (0.0, 0.0, -0.7071067811865475, 0.7071067811865475)
ROT_R_T = (0.0, 0.0, 0.7071067811865475, 0.7071067811865475)
ROT_L_DOWN = quat_euler(pitch=-70, roll=-10)
ROT_R_DOWN = quat_euler(pitch=-70, roll=10)
ROT_FWD = quat_euler(pitch=0)
ROT_UP = quat_euler(pitch=80)

HEAD_Y = 1.50
POSE_IDLE = {"left_controller": ((-0.22, 0.85, -0.08), ROT_L_DOWN),
             "right_controller": ((0.22, 0.85, -0.08), ROT_R_DOWN),
             "hip": ((0.0, 1.07, -0.05), (0, 0, 0, 1)),
             "left_foot": ((-0.09, 0.26, 0.10), (0, 0, 0, 1)),
             "right_foot": ((0.09, 0.26, 0.10), (0, 0, 0, 1))}

OPEN = {"thumb": 0.0, "index": 0.0, "middle": 0.0, "ring": 0.0, "pinky": 0.0}
RELAX = {"thumb": 0.2, "index": 0.25, "middle": 0.3, "ring": 0.35, "pinky": 0.4}
FIST = {"thumb": 1.0, "index": 1.0, "middle": 1.0, "ring": 1.0, "pinky": 1.0}
POINT = {"thumb": 1.0, "index": 0.0, "middle": 1.0, "ring": 1.0, "pinky": 1.0}
THUMB = {"thumb": 0.0, "index": 1.0, "middle": 1.0, "ring": 1.0, "pinky": 1.0}

GESTURES = {"wave": 2.5, "nod": 1.2, "shake": 1.2, "point": 2.0, "clap": 2.0, "thumbs_up": 2.0, "dance": 8.0}


@dataclass
class BodyState:
    rig_yaw: float = 0.0                  # accumulated body facing (deg)
    look_yaw: float = 0.0                 # head relative to body (deg)
    look_target: float = 0.0
    move_x: float = 0.0
    move_y: float = 0.0
    jump: bool = False
    turn: float = 0.0
    gesture: str | None = None
    gesture_t0: float = 0.0
    inputs_extra: dict = field(default_factory=dict)


class VRBody:
    """Streams full pose frames at `rate` Hz from a background thread (Windows asyncio timers are too coarse)."""

    def __init__(self, host: str = "127.0.0.1", port: int = 39570, rate: float = 60.0,
                 turn_rate_dps: float = 90.0, look_limit: float = 35.0, clock=time.perf_counter):
        self.addr = (host, port)
        self.rate, self.turn_rate_dps, self.look_limit = rate, turn_rate_dps, look_limit
        self.clock = clock
        self.state = BodyState()
        self._lock = threading.Lock()
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._last = clock()
        self.frames_sent = 0
        self.t0 = clock()

    # ---------------- control-side API (called by the Agent) ----------------
    def apply(self, a: Action) -> None:
        a = a.clamp()
        with self._lock:
            s = self.state
            s.move_x, s.move_y, s.jump = a.strafe, a.forward, a.jump
            s.turn = a.turn                                    # integrated in tick()
            if a.look is not None:
                s.look_target = max(-self.look_limit, min(self.look_limit, a.look))
            if a.gesture and (s.gesture != a.gesture or self.clock() - s.gesture_t0 > GESTURES.get(a.gesture, 2)):
                if a.gesture in GESTURES:
                    s.gesture, s.gesture_t0 = a.gesture, self.clock()

    def release_all(self) -> None:
        with self._lock:
            s = self.state
            s.move_x = s.move_y = 0.0
            s.jump = False
            s.turn = 0.0
        self.send_frame()

    @property
    def head_yaw(self) -> float:
        """World yaw of the view (body + head), for perception dead reckoning."""
        return self.state.rig_yaw + self.state.look_yaw

    # ---------------- frame building ----------------
    def tick(self, now: float | None = None) -> dict:
        now = self.clock() if now is None else now
        with self._lock:
            dt = min(0.1, max(0.0, now - self._last))
            self._last = now
            s = self.state
            s.rig_yaw = (s.rig_yaw + s.turn * self.turn_rate_dps * dt + 180) % 360 - 180
            s.look_yaw += (s.look_target - s.look_yaw) * min(1.0, dt * 4)      # smooth head turn
            if s.gesture and now - s.gesture_t0 > GESTURES[s.gesture]:
                s.gesture = None
            return self.build_frame(now - self.t0, s)

    def build_frame(self, t: float, s: BodyState) -> dict:
        breathe = 0.006 * math.sin(t * 2 * math.pi * 0.25)
        sway = 1.5 * math.sin(t * 2 * math.pi * 0.1)
        head_pos = (0.0, HEAD_Y + breathe, 0.0)
        head_yaw, head_pitch, head_roll = s.look_yaw + sway * 0.3, 0.0, 0.0
        parts = {k: (p, r) for k, (p, r) in POSE_IDLE.items()}
        fingers_l, fingers_r = RELAX, RELAX
        g = s.gesture
        gt = t - (s.gesture_t0 - self.t0) if g else 0.0
        ramp = min(1.0, gt / 0.3, max(0.0, (GESTURES.get(g, 1) - gt) / 0.3)) if g else 0.0

        def blend(name, pos, rot):
            p0, _ = parts[name]
            parts[name] = (lerp(p0, pos, ramp), rot if ramp > 0.5 else parts[name][1])

        if g == "wave":
            blend("right_controller", (0.32 + 0.08 * math.sin(gt * 2 * math.pi * 2), 1.62, -0.18), ROT_UP)
            fingers_r = OPEN
        elif g == "nod":
            head_pitch = -15 * math.sin(gt * 2 * math.pi * 1.6) * ramp
        elif g == "shake":
            head_yaw += 20 * math.sin(gt * 2 * math.pi * 1.6) * ramp
        elif g == "point":
            blend("right_controller", (0.18, 1.38, -0.58), ROT_FWD)
            fingers_r = POINT
        elif g == "thumbs_up":
            blend("right_controller", (0.2, 1.25, -0.4), ROT_UP)
            fingers_r = THUMB
        elif g == "clap":
            gap = 0.02 + 0.08 * (0.5 + 0.5 * math.cos(gt * 2 * math.pi * 2.5))
            blend("left_controller", (-gap, 1.25, -0.38), quat_euler(roll=90))
            blend("right_controller", (gap, 1.25, -0.38), quat_euler(roll=-90))
            fingers_l = fingers_r = OPEN
        elif g == "dance":
            beat = gt * 2 * math.pi * 2.0                       # 120 BPM
            bounce = 0.04 * abs(math.sin(beat / 2))
            head_pos = (0.03 * math.sin(beat / 2), head_pos[1] - bounce, 0.0)
            head_roll = 6 * math.sin(beat / 2)
            parts["hip"] = ((0.04 * math.sin(beat / 2), 1.07 - bounce, -0.05), quat_euler(roll=-5 * math.sin(beat / 2)))
            blend("left_controller", (-0.35, 1.3 + 0.25 * math.sin(beat), -0.2), ROT_UP)
            blend("right_controller", (0.35, 1.3 - 0.25 * math.sin(beat), -0.2), ROT_UP)
            fingers_l = fingers_r = OPEN

        devices = {"hmd": self._dev(head_pos, quat_euler(head_yaw, head_pitch, head_roll), s.rig_yaw)}
        for name, (pos, rot) in parts.items():
            devices[name] = self._dev(pos, rot, s.rig_yaw)
        inputs = {
            "left_controller": {"joystick_x": round(s.move_x, 4), "joystick_y": round(s.move_y, 4),
                                "finger_bends": fingers_l},
            "right_controller": {"a_click": bool(s.jump), "finger_bends": fingers_r},
        }
        for k, extra in s.inputs_extra.items():
            inputs.setdefault(k, {}).update(extra)
        return {"version": 1, "devices": devices, "inputs": inputs}

    @staticmethod
    def _dev(pos, rot, rig_yaw):
        p = rotate_y(pos, rig_yaw)
        q = quat_mul(quat_euler(yaw=rig_yaw), rot)
        p = tuple(max(-POS_LIMIT, min(POS_LIMIT, v)) for v in p)
        n = math.sqrt(sum(c * c for c in q)) or 1.0
        return {"valid": True, "connected": True,
                "pose": {"position": [round(v, 5) for v in p], "rotation_xyzw": [round(c / n, 6) for c in q]}}

    # ---------------- transport ----------------
    def send_frame(self, frame: dict | None = None) -> int:
        frame = frame or self.tick()
        data = json.dumps(frame, separators=(",", ":")).encode()
        if len(data) >= MAX_DATAGRAM:
            raise ValueError(f"frame too large: {len(data)} bytes")
        self._sock.sendto(data, self.addr)
        self.frames_sent += 1
        return len(data)

    def _run(self) -> None:
        period = 1.0 / self.rate
        nxt = time.perf_counter()
        while not self._stop.is_set():
            try:
                self.send_frame()
            except OSError as e:
                log.warning("vr body send failed: %s", e)
            nxt += period
            delay = nxt - time.perf_counter()
            if delay > 0.002:
                time.sleep(delay - 0.001)
            while time.perf_counter() < nxt:      # short spin for accurate 60 Hz on Windows
                pass
            if time.perf_counter() - nxt > 0.25:
                nxt = time.perf_counter()

    def start(self) -> None:
        if not self._thread:
            self._thread = threading.Thread(target=self._run, daemon=True, name="vr-body")
            self._thread.start()

    def stop(self) -> None:
        self.release_all()
        self._stop.set()


class DriverLog:
    """Listens to AnyaDance's loopback multicast log to confirm frames are accepted (health check)."""

    def __init__(self, group: str = "239.255.39.71", port: int = 39571):
        self.group, self.port = group, port
        self.accepted = self.rejected = 0
        self.y_clamped: set[str] = set()
        self.last_detail = ""
        self.haptics: list[dict] = []
        self._sock = None
        self._stop = threading.Event()

    def _open(self):
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("", self.port))
        s.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP,
                     struct.pack("=4s4s", socket.inet_aton(self.group), socket.inet_aton("127.0.0.1")))
        s.settimeout(0.5)
        return s

    def handle(self, ev: dict) -> None:
        if ev.get("version") != 1:
            return
        if ev.get("event") == "command_processed":
            cmd = ev.get("command", {})
            if cmd.get("accepted"):
                self.accepted += 1
            else:
                self.rejected += 1
            self.y_clamped |= set(cmd.get("y_clamped", []))
            self.last_detail = ev.get("detail", "")
        elif ev.get("event") == "haptic_vibration":       # e.g. a game buzzing our controller
            self.haptics.append({"device": ev.get("device"), **ev.get("haptic", {})})
            del self.haptics[:-50]

    def _run(self) -> None:
        self._sock = self._open()
        while not self._stop.is_set():
            try:
                data, _ = self._sock.recvfrom(65507)
                self.handle(json.loads(data.decode("utf-8")))
            except socket.timeout:
                continue
            except (OSError, ValueError):
                continue
        self._sock.close()

    def start(self) -> None:
        threading.Thread(target=self._run, daemon=True, name="anyadance-log").start()

    def stop(self) -> None:
        self._stop.set()
