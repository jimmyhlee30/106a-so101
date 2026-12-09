"""Talking to the arms on the Jetson, for the other camera/ scripts: guarded server connections,
read-only joint angles, "is someone using this arm", and moving two arms in step. No hand-taught poses:
paths are computed from the camera (pinch_left.py picks up, place_cam.py plans the placing).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from guarded_server import GRIP_SPEED, J5, LIMITS, RIGHT_ID, RIGHT_PORT  # noqa: E402

HOST = os.environ.get("JETSON", "dwijen@dwijen")
ARMS = ("left", "right")
GRIP_OPEN, GRIP_CLOSED = 100.0, 2.0

# read-only: opens each bus, reads angles and the motors' ranges, changes nothing
READ = """
import json, os, sys
sys.dont_write_bytecode = True
sys.path[:0] = [os.path.expanduser("~/jimmy-so101"), os.path.expanduser("~/sewing/camera")]
from guarded_server import reachable_limits
from arm_io import CALIB_ID, PORT
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
where = {"left": (PORT, CALIB_ID), "right": (%r, %r)}
out = {}
for side in %r:
    port, cid = where[side]
    r = SO101Follower(SO101FollowerConfig(port=port, id=cid, disable_torque_on_disconnect=False))
    if not r.calibration:
        sys.exit("no calibration file for " + cid + ": calibrate the " + side + " arm first")
    r.bus.connect()
    out[side] = {"q": r.bus.sync_read("Present_Position"),
                 "limits": reachable_limits(r.calibration, r.bus.read_calibration())}
    r.bus.disconnect(disable_torque=False)
print(json.dumps(out))
"""


def move_together(arms, targets, speed, now):
    """Move the arms in `targets` so that they start and finish together. If one stops, stop the other
    MOVING ones; an arm that is only holding stays as it is. `now` holds each arm's last commanded
    joints and is updated."""
    seconds = max([0.5] + [abs(t[j] - now[n][j]) / (GRIP_SPEED if j == "gripper" else speed)
                           for n, t in targets.items() for j in t])
    failures = []

    def one(name):
        try:
            arms[name](op="move", q=targets[name], speed=speed, seconds=seconds)
        except Exception as e:                      # noqa: BLE001
            failures.append(f"{name}: {e}")
            for other in targets:
                if other != name:
                    arms[other].stop()

    threads = [threading.Thread(target=one, args=(n,), daemon=True) for n in targets]
    for t in threads:
        t.start()
    try:
        for t in threads:
            t.join()
    except KeyboardInterrupt:
        for name in targets:
            arms[name].stop()
        for t in threads:
            t.join()
        raise
    if failures:
        raise RuntimeError("; ".join(failures))
    for n, t in targets.items():
        now[n].update(t)


class Remote:
    """One guarded_server.py on the Jetson. `q` is the arm's pose when it connected."""

    def __init__(self, side, max_speed, park=None):
        cmd = ("cd ~/jimmy-so101 && PYTHONDONTWRITEBYTECODE=1 ~/lerobot-env/bin/python -u guarded_server.py "
               f"--arm {side} --max-speed {max_speed:g}")
        if park:                                    # finish and go limp here, not where it started
            cmd += " --park=" + ",".join(f"{park[j]:.2f}" for j in J5)
        # own session: Ctrl-C must not kill ssh before the server has backed out and reported
        self.p = subprocess.Popen(["ssh", HOST, cmd], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  text=True, start_new_session=True)
        self.side, self.ended = side, False
        self.q = self._check(self._get())["q"]

    def _get(self):
        for line in self.p.stdout:
            if line.startswith("{"):
                return json.loads(line)
        self.ended = True
        raise RuntimeError("arm server ended")

    def _check(self, r):
        if "error" in r:
            self.ended = True
            raise RuntimeError(f"arm stopped: {r['error']} (back at start: {r.get('at_start')}, torque off)")
        return r

    def __call__(self, **c):
        self.p.stdin.write(json.dumps(c) + "\n")
        self.p.stdin.flush()
        return self._check(self._get())

    def stop(self):
        """Anything sent during a move stops it; the server then backs out and exits."""
        try:
            self.p.stdin.write(json.dumps({"op": "quit"}) + "\n")
            self.p.stdin.flush()
        except (OSError, ValueError):               # already gone
            pass

    def quit(self):
        if self.ended:
            return
        self.stop()
        try:
            r = self._get()
            while "done" not in r:                  # the reply to an interrupted move may come first
                r = self._get()
            print(self.side, r)
        except Exception as e:                      # noqa: BLE001
            print(self.side, "quit:", e)


# what holds each requested arm's serial port (another arm's user does not matter). The left port is
# written out here: it used to be scraped from the teammate's arm_io.py, which has since changed shape.
LEFT_PORT = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B79082903-if00"
BUSY = """
for side in %s; do
  if [ $side = left ]; then port=%s; else port=%s; fi
  dev=$(readlink -e $port) || { echo "$side arm: board not found" >&2; exit 1; }
  for pid in $(fuser $dev 2>/dev/null); do echo "$side arm: $(ps -o pid=,args= -p $pid)"; done
done
true
"""


def arm_in_use(sides):
    r = subprocess.run(["ssh", HOST, "bash -s"], input=BUSY % (" ".join(sides), LEFT_PORT, RIGHT_PORT),
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"cannot check the arms on {HOST}:\n{r.stderr[-500:]}")
    return r.stdout.strip()


def read_arms(sides):
    r = subprocess.run(["ssh", HOST, "PYTHONDONTWRITEBYTECODE=1 ~/lerobot-env/bin/python -"],
                       input=READ % (RIGHT_PORT, RIGHT_ID, list(sides)), capture_output=True, text=True)
    lines = [x for x in r.stdout.splitlines() if x.startswith("{")]
    if not lines:
        raise SystemExit("could not read the arms:\n" + r.stderr[-800:])
    return json.loads(lines[-1])
