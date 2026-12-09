"""Guarded replacement for arm_server.py: same JSON-line protocol, run from ~/jimmy-so101.

    PYTHONDONTWRITEBYTECODE=1 ~/lerobot-env/bin/python -u guarded_server.py [--arm left|right] [--max-speed 10] [--park P,L,E,WF,WR]

  {"op": "read"}                          -> {"q": {...}}
  {"op": "move", "q": {...}, "speed": 15} -> {"q": {...}}   optional "seconds": take at least this long
                                             (used to keep two arms in step)
  {"op": "frame"}                         -> saves /tmp/srv.png + /tmp/srv_d.npy, {"ok": true}
  {"op": "stay"}                          -> {"ok": true}   quit then goes limp here, not back the way it came
  {"op": "quit"}                          -> back the way it came, torque off

Guards:
  - no jump at start: goal position := present position before torque comes on
  - speed capped at --max-speed, whatever the caller asks
  - targets outside the joint limits, including the range stored in the motors, are refused before
    anything moves (the motors' calibration may differ from the saved file: they would silently clamp)
  - no command more than max_relative_target = 5 deg from the present position (arm joints)
  - stall: an arm joint more than STALL_DEG behind its command stops the move and stops pushing
  - anything arriving on stdin during a move (a line, or the connection closing) stops it
  - after a stop or an error: back through the visited waypoints, not straight to the start
  - the arm goes limp where it started, or, with --park, at that resting pose instead (for starting
    while someone holds the arm up): every way out ends there
Only reads arm_io.py and /tmp/sewing_latest_*; writes only /tmp/srv*.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import math
import os
import select
import shutil
import signal
import sys
import time

J5 = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
JOINTS = J5 + ["gripper"]
LIMITS = {"shoulder_pan": (-100, 100), "shoulder_lift": (-100, 100), "elbow_flex": (-100, 100),
          "wrist_flex": (-100, 100), "wrist_roll": (-160, 160), "gripper": (0, 100)}
HZ = 50
STALL_DEG = 10.0
GRIP_SPEED = 60.0          # gripper units per second
SAME_POINT_DEG = 1.0       # two waypoints closer than this count as the same one
LATEST = "/tmp/sewing_latest_"
# left: port and calibration id come from the teammate's arm_io.py
RIGHT_PORT = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5AE6058506-if00"
RIGHT_ID = "so101_right"
NUDGE, NUDGE_LIMIT = 0.002, 0.016      # m: one height correction, and the most in either direction


# Gripper positions measured by hand on 2026-12-08, jaws squeezed shut: (motor's homing offset, raw reading).
# The saved calibration files disagree between the arms about what 0 and 100 mean, so the server uses these.
GRIP_SHUT = {"left": (844, 2033), "right": (1361, 2038)}
GRIP_SQUEEZE, GRIP_SPAN_OPEN = 400, 865    # raw ticks past shut for "0", and open for "100" (about 76 deg)


def gripper_range(side, motor_cal):
    """(range_min, range_max) to read and command this gripper with, or None to keep the saved file: if the
    motor's homing offset has changed since the measurement, the numbers no longer mean anything."""
    homing, shut = GRIP_SHUT[side]
    if motor_cal.homing_offset != homing:
        return None
    return max(shut - GRIP_SQUEEZE, motor_cal.range_min), min(shut + GRIP_SPAN_OPEN, motor_cal.range_max)


class Abort(Exception):
    pass


def reachable_limits(file_cal, motor_cal):
    """LIMITS narrowed to what the motors will accept, in the degrees the saved file produces
    (degrees = (raw - middle of the file's range) * 360 / 4095). The gripper keeps its 0..100:
    squeezing against its stored end stop is how it closes."""
    out = dict(LIMITS)
    for j in J5:
        mid = (file_cal[j].range_min + file_cal[j].range_max) / 2
        lo, hi = ((v - mid) * 360 / 4095 for v in (motor_cal[j].range_min, motor_cal[j].range_max))
        out[j] = (max(LIMITS[j][0], lo), min(LIMITS[j][1], hi))
    return out


def level_slide_points(edge, rad, z_grasp, under, back, above=0.05):
    """Grasp-centre waypoints for a level slide under an overhanging edge: come down beside the edge,
    off the cloth, then slide straight in. `edge` is where the slide line meets the cloth's edge, `rad`
    the horizontal unit slide direction, `under` how far past the edge to go. Used by pinch_left.py."""
    def at(along, z):
        return (edge[0] + rad[0] * along, edge[1] + rad[1] * along, z)

    pts = [("start", at(-back, z_grasp + above))]
    pts += [(f"down{k}", at(-back, z_grasp + above * (1 - k / 3))) for k in (1, 2, 3)]
    pts += [(f"slide{k}", at(-back + k * (back + under) / 5, z_grasp)) for k in range(1, 6)]
    return pts


def approach_points(now, start, z_high):
    """Grasp-centre waypoints from where the claw rests to `start` without sweeping across the cloth:
    straight up to `z_high` (if lower), across at that height, turning about the base, then down.
    Used by pinch_left.py."""
    z = max(now[2], z_high)
    pts = []
    if z - now[2] > 0.01:
        pts += [(f"rise{k}", (now[0], now[1], now[2] + (z - now[2]) * k / 3)) for k in (1, 2, 3)]
    a0, a1 = math.atan2(now[1], now[0]), math.atan2(start[1], start[0])
    r0, r1 = math.hypot(now[0], now[1]), math.hypot(start[0], start[1])
    for k in (1, 2, 3, 4):
        a, r = a0 + (a1 - a0) * k / 4, r0 + (r1 - r0) * k / 4
        pts.append((f"over{k}", (r * math.cos(a), r * math.sin(a), z)))
    pts.append(("above", (start[0], start[1], (z + start[2]) / 2)))
    return pts


def wait_for_contact(ask, move_to_height, log=print):
    """Hold with the claw open until the operator says the bottom claw touches the cloth.
    u / d nudge the height, c closes, q gives up. Returns the height correction (m), or None.
    Used by pinch_left.py on the Mac."""
    dz = 0.0
    while True:
        k = ask(f"bottom claw at {1000 * dz:+.0f} mm. Touching the cloth?  c = close, u = up, d = down, q = back out: ")
        k = k.strip().lower()
        if k == "c":
            return dz
        if k == "q":
            return None
        if k not in ("u", "d"):
            continue
        new = dz + (NUDGE if k == "u" else -NUDGE)
        if abs(new) > NUDGE_LIMIT + 1e-9:
            log(f"limit reached ({1000 * NUDGE_LIMIT:.0f} mm): back out and check the calibration")
            continue
        try:
            move_to_height(new)
        except ValueError as e:                          # no joint angles for that height
            log(e)
            continue
        dz = new


def parse_park(text):
    """"pan,lift,elbow,wrist_flex,wrist_roll" -> pose. A resting pose may lie a little past the limits."""
    try:
        values = [float(v) for v in text.split(",")]
    except ValueError:
        raise Abort(f"bad --park {text!r}")
    if len(values) != len(J5):
        raise Abort(f"--park needs {len(J5)} angles")
    for j, v in zip(J5, values):
        if not LIMITS[j][0] - 10 <= v <= LIMITS[j][1] + 10:      # also refuses NaN
            raise Abort(f"--park {j}={v} is not a plausible resting angle")
    return dict(zip(J5, values))


class Guarded:
    """Motion with the guards above. `read` returns {joint: value}; `send` takes the same."""

    def __init__(self, read, send, max_speed=10.0, sleep=time.sleep, should_stop=lambda: False, limits=LIMITS, park=None):
        self.read, self.send, self.sleep, self.should_stop = read, send, sleep, should_stop
        self.max_speed, self.limits = max_speed, limits
        self.cmd = dict(read())
        self.trail = [dict(self.cmd)]             # waypoints to back out through; [0] is where it goes limp
        if park:
            self.trail.insert(0, {**self.cmd, **park})

    def _hold(self):
        """Stop pushing: command the arm joints to where they are."""
        now = self.read()
        self.cmd.update({j: now[j] for j in J5})
        self.send(dict(self.cmd))

    def _check_lag(self):
        now = self.read()
        j = max(J5, key=lambda k: abs(now[k] - self.cmd[k]))
        if abs(now[j] - self.cmd[j]) > STALL_DEG:
            lag = abs(now[j] - self.cmd[j])
            self._hold()
            raise Abort(f"{j} is {lag:.1f} deg behind its command (blocked?)")

    def _glide(self, target, speed, stoppable=True, min_seconds=0.0):
        start = dict(self.cmd)
        seconds = max(max(abs(target[j] - start[j]) for j in J5) / min(speed, self.max_speed),
                      abs(target["gripper"] - start["gripper"]) / GRIP_SPEED, 0.5, min_seconds)
        steps = math.ceil(seconds * HZ)
        for i in range(1, steps + 1):
            if stoppable and self.should_stop():
                self._hold()
                raise Abort("stop requested")
            s = 0.5 - 0.5 * math.cos(math.pi * i / steps)
            self.cmd = {j: target[j] if i == steps else start[j] + s * (target[j] - start[j]) for j in JOINTS}
            self.send(dict(self.cmd))
            self.sleep(1 / HZ)
            if i % 5 == 0:
                self._check_lag()
        self.sleep(0.4)
        self._check_lag()

    def move(self, target, speed=10.0, seconds=0.0):
        if not speed > 0:
            raise Abort(f"speed must be positive, got {speed}")
        if not 0 <= seconds <= 120:
            raise Abort(f"seconds must be 0..120, got {seconds}")
        unknown = set(target) - set(JOINTS)
        if unknown:
            raise Abort(f"unknown joints {sorted(unknown)}")
        for j, v in target.items():
            lo, hi = self.limits[j]
            if not lo <= v <= hi:                 # also refuses NaN
                raise Abort(f"{j}={v:.1f} is outside its limit {lo:.1f}..{hi:.1f}")
        full = {**self.cmd, **target}
        self._glide(full, speed, min_seconds=seconds)
        for k, point in enumerate(self.trail):    # back at an earlier waypoint: forget what came after it
            if max(abs(point[j] - full[j]) for j in J5) < SAME_POINT_DEG:
                del self.trail[k + 1:]
                break
        else:
            self.trail.append(full)
        return self.read()

    def stay(self):
        """Make the present pose the place to finish: no going back over the way it came."""
        self.trail = [dict(self.cmd)]

    def go_home(self):
        """Back through the waypoints to the start pose, gripper unchanged. False if it got blocked."""
        try:
            for point in reversed(self.trail):
                self._glide({**point, "gripper": self.cmd["gripper"]}, self.max_speed, stoppable=False)
            return True
        except Abort as e:
            print("could not get back:", e, file=sys.stderr, flush=True)
            return False


# --------------------------------------------------------------------------- hardware
RETRIES = 5                # a motor's reply is sometimes garbled on these buses: ask again


def retried(fn, *args, tries=RETRIES):
    for k in range(tries):
        try:
            return fn(*args)
        except ConnectionError:
            if k == tries - 1:
                raise


def energise(bus, configure, retries=RETRIES):
    """Configure with torque off, then torque on. If anything still fails after the retries, torque goes off on
    every motor before the error is raised: an arm is never left half switched on."""
    try:
        bus.disable_torque(num_retry=retries)
        configure()
        bus.enable_torque(num_retry=retries)
    except BaseException:
        try:
            bus.disable_torque(num_retry=retries)
        except Exception as e:                             # noqa: BLE001
            print("COULD NOT SWITCH TORQUE OFF:", e, "- support the arm and unplug its power", file=sys.stderr,
                  flush=True)
        raise


def connect(side="left"):
    """Open one arm and enable torque without a jump. Returns (robot, read, send, limits)."""
    sys.dont_write_bytecode = True
    sys.path.insert(0, os.path.expanduser("~/sewing/camera"))
    if side == "left":
        from arm_io import CALIB_ID, PORT
    else:
        PORT, CALIB_ID = RIGHT_PORT, RIGHT_ID
    from lerobot.motors.feetech import OperatingMode
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

    # LeRobot warns on every tick it applies the 5 deg cap; the stall check reports what matters
    logging.getLogger().addFilter(lambda r: "had to be clamped" not in r.getMessage())
    caps = {**{j: 5.0 for j in J5}, "gripper": 100.0}     # a capped gripper could not squeeze the cloth
    robot = SO101Follower(SO101FollowerConfig(port=PORT, id=CALIB_ID, max_relative_target=caps,
                                              disable_torque_on_disconnect=False))
    if not robot.calibration:
        raise SystemExit(f"no calibration file for {CALIB_ID!r}: calibrate that arm first")
    bus = robot.bus
    bus.connect()
    # Keep reading through the saved file (the camera calibration was fitted in those degrees) and
    # write nothing to the motors' calibration; just respect the range they actually enforce.
    motor_cal = bus.read_calibration()
    limits = reachable_limits(robot.calibration, motor_cal)
    span = gripper_range(side, motor_cal["gripper"])
    if span:                                               # in memory only: nothing is written anywhere
        bus.calibration = {**bus.calibration,
                           "gripper": dataclasses.replace(bus.calibration["gripper"], range_min=span[0], range_max=span[1])}
    else:
        print("note: the gripper was recalibrated since it was measured; using the saved file", file=sys.stderr, flush=True)
    if not bus.is_calibrated:
        print(f"note: motor calibration differs from the saved {CALIB_ID!r} file; limits narrowed to "
              + ", ".join(f"{j} {lo:.0f}..{hi:.0f}" for j, (lo, hi) in limits.items() if j in J5),
              file=sys.stderr, flush=True)
    def write(name, motor, value):
        bus.write(name, motor, value, num_retry=RETRIES)

    def configure():
        retried(bus.configure_motors)
        for m in bus.motors:
            write("Operating_Mode", m, OperatingMode.POSITION.value)
            write("P_Coefficient", m, 16)
            write("I_Coefficient", m, 0)
            write("D_Coefficient", m, 32)
            if m == "gripper":
                write("Max_Torque_Limit", m, 500)
                write("Protection_Current", m, 250)
                write("Overload_Torque", m, 25)
        # raw ticks: converting would clip a gripper opened past its range, and it would jump at torque on
        here = bus.sync_read("Present_Position", normalize=False, num_retry=RETRIES)
        bus.sync_write("Goal_Position", here, normalize=False, num_retry=RETRIES)

    energise(bus, configure)

    def read():
        return dict(bus.sync_read("Present_Position", num_retry=RETRIES))

    def send(cmd):
        retried(robot.send_action, {f"{j}.pos": v for j, v in cmd.items()})

    return robot, read, send, limits


def say(obj):
    try:
        print(json.dumps(obj), flush=True)
    except OSError:                                        # connection gone: still finish safely
        pass


def grab_frame():
    import numpy as np

    t = time.time()
    while os.path.getmtime(LATEST + "color.png") < t + 0.3:
        if time.time() - t > 5:
            raise Abort("camera viewer not writing frames")
        time.sleep(0.05)
    shutil.copy(LATEST + "color.png", "/tmp/srv.png")
    np.save("/tmp/srv_d.npy", np.load(LATEST + "depth.npy").astype(np.float32))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", choices=["left", "right"], default="left")
    ap.add_argument("--max-speed", type=float, default=10.0, help="deg/s, 1..30")
    ap.add_argument("--park", help="resting pose to finish at: pan,lift,elbow,wrist_flex,wrist_roll")
    a = ap.parse_args()
    park = None
    if a.park:
        try:
            park = parse_park(a.park)
        except Abort as e:
            raise SystemExit(str(e))
    if not 1 <= a.max_speed <= 30:
        raise SystemExit("--max-speed must be between 1 and 30")

    def interrupt(*_):
        raise KeyboardInterrupt

    for s in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(s, interrupt)

    robot, read, send, limits = connect(a.arm)
    arm, reason = None, None
    try:
        arm = Guarded(read, send, a.max_speed, limits=limits, park=park,
                      should_stop=lambda: bool(select.select([sys.stdin], [], [], 0)[0]))
        say({"ready": True, "q": arm.cmd})
        while True:
            line = sys.stdin.readline()
            if not line:
                break
            c = json.loads(line)
            if c["op"] == "read":
                say({"q": read()})
            elif c["op"] == "move":
                say({"q": arm.move(c["q"], c.get("speed", a.max_speed), c.get("seconds", 0.0))})
            elif c["op"] == "stay":
                arm.stay()
                say({"ok": True})
            elif c["op"] == "frame":
                grab_frame()
                say({"ok": True})
            elif c["op"] == "quit":
                break
            else:
                raise Abort(f"unknown op {c['op']!r}")
    except KeyboardInterrupt:
        reason = "interrupted"
    except Exception as e:                                 # noqa: BLE001  (any failure: back out)
        reason = str(e) or repr(e)
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)       # a second Ctrl-C must not cut the way back
        home = False
        try:
            if reason:
                print("STOPPING:", reason, "- backing out", file=sys.stderr, flush=True)
            home = arm is not None and arm.go_home()
        finally:
            if not home:
                print("SUPPORT THE ARM: torque off in 10 s", file=sys.stderr, flush=True)
                time.sleep(10)
            robot.bus.disconnect(disable_torque=True)
            end = {"done": True, "torque": "off", "at_start": bool(home)}
            say({**end, "error": reason} if reason else end)


if __name__ == "__main__":
    main()
