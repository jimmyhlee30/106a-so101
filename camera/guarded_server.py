"""Guarded replacement for arm_server.py: same JSON-line protocol, left arm, run from ~/jimmy-so101.

    PYTHONDONTWRITEBYTECODE=1 ~/lerobot-env/bin/python -u guarded_server.py [--max-speed 10]

  {"op": "read"}                          -> {"q": {...}}
  {"op": "move", "q": {...}, "speed": 15} -> {"q": {...}}
  {"op": "frame"}                         -> saves /tmp/srv.png + /tmp/srv_d.npy, {"ok": true}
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
Only reads arm_io.py and /tmp/sewing_latest_*; writes only /tmp/srv*.
"""
from __future__ import annotations

import argparse
import json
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
NUDGE, NUDGE_LIMIT = 0.002, 0.016      # m: one height correction, and the most in either direction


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


class Guarded:
    """Motion with the guards above. `read` returns {joint: value}; `send` takes the same."""

    def __init__(self, read, send, max_speed=10.0, sleep=time.sleep, should_stop=lambda: False, limits=LIMITS):
        self.read, self.send, self.sleep, self.should_stop = read, send, sleep, should_stop
        self.max_speed, self.limits = max_speed, limits
        self.cmd = dict(read())
        self.trail = [dict(self.cmd)]             # waypoints to back out through; [0] is the start pose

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

    def _glide(self, target, speed, stoppable=True):
        start = dict(self.cmd)
        seconds = max(max(abs(target[j] - start[j]) for j in J5) / min(speed, self.max_speed),
                      abs(target["gripper"] - start["gripper"]) / GRIP_SPEED, 0.5)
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

    def move(self, target, speed=10.0):
        if not speed > 0:
            raise Abort(f"speed must be positive, got {speed}")
        unknown = set(target) - set(JOINTS)
        if unknown:
            raise Abort(f"unknown joints {sorted(unknown)}")
        for j, v in target.items():
            lo, hi = self.limits[j]
            if not lo <= v <= hi:                 # also refuses NaN
                raise Abort(f"{j}={v:.1f} is outside its limit {lo:.1f}..{hi:.1f}")
        full = {**self.cmd, **target}
        self._glide(full, speed)
        for k, point in enumerate(self.trail):    # back at an earlier waypoint: forget what came after it
            if max(abs(point[j] - full[j]) for j in J5) < SAME_POINT_DEG:
                del self.trail[k + 1:]
                break
        else:
            self.trail.append(full)
        return self.read()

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
def connect():
    """Open the left arm and enable torque without a jump. Returns (robot, read, send, limits)."""
    sys.dont_write_bytecode = True
    sys.path.insert(0, os.path.expanduser("~/sewing/camera"))
    from arm_io import CALIB_ID, PORT
    from lerobot.motors.feetech import OperatingMode
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

    caps = {**{j: 5.0 for j in J5}, "gripper": 100.0}     # a capped gripper could not squeeze the cloth
    robot = SO101Follower(SO101FollowerConfig(port=PORT, id=CALIB_ID, max_relative_target=caps,
                                              disable_torque_on_disconnect=False))
    bus = robot.bus
    bus.connect()
    # Keep reading through the saved file (the camera calibration was fitted in those degrees) and
    # write nothing to the motors' calibration; just respect the range they actually enforce.
    limits = reachable_limits(robot.calibration, bus.read_calibration())
    if not bus.is_calibrated:
        print(f"note: motor calibration differs from the saved {CALIB_ID!r} file; limits narrowed to "
              + ", ".join(f"{j} {lo:.0f}..{hi:.0f}" for j, (lo, hi) in limits.items() if j in J5),
              file=sys.stderr, flush=True)
    with bus.torque_disabled():                            # torque comes back on when this block ends
        bus.configure_motors()
        for m in bus.motors:
            bus.write("Operating_Mode", m, OperatingMode.POSITION.value)
            bus.write("P_Coefficient", m, 16)
            bus.write("I_Coefficient", m, 0)
            bus.write("D_Coefficient", m, 32)
            if m == "gripper":
                bus.write("Max_Torque_Limit", m, 500)
                bus.write("Protection_Current", m, 250)
                bus.write("Overload_Torque", m, 25)
        bus.sync_write("Goal_Position", bus.sync_read("Present_Position"))

    def read():
        return dict(bus.sync_read("Present_Position"))

    def send(cmd):
        robot.send_action({f"{j}.pos": v for j, v in cmd.items()})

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
    ap.add_argument("--max-speed", type=float, default=10.0, help="deg/s, 1..30")
    a = ap.parse_args()
    if not 1 <= a.max_speed <= 30:
        raise SystemExit("--max-speed must be between 1 and 30")

    def interrupt(*_):
        raise KeyboardInterrupt

    for s in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(s, interrupt)

    robot, read, send, limits = connect()
    arm, reason = None, None
    try:
        arm = Guarded(read, send, a.max_speed, limits=limits,
                      should_stop=lambda: bool(select.select([sys.stdin], [], [], 0)[0]))
        say({"ready": True, "q": arm.trail[0]})
        while True:
            line = sys.stdin.readline()
            if not line:
                break
            c = json.loads(line)
            if c["op"] == "read":
                say({"q": read()})
            elif c["op"] == "move":
                say({"q": arm.move(c["q"], c.get("speed", a.max_speed))})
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
