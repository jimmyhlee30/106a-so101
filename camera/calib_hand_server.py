"""Jetson side of calib_hand.py: on each "snap" line, read the left arm's joint angles (torque is NOT
touched: the arm stays limp so a person can move it) and copy the D405 viewer's newest colour + depth frame.

    echo snap | PYTHONDONTWRITEBYTECODE=1 ~/lerobot-env/bin/python calib_hand_server.py

Reads ~/sewing/camera/arm_io.py and /tmp/sewing_latest_*; writes only /tmp/handeye3.
Replies with one JSON line per command. The viewer (live_view.py) must be running.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.expanduser("~/sewing/camera"))
from arm_io import Arm  # noqa: E402

LATEST = "/tmp/sewing_latest_"
OUT = "/tmp/handeye3"
J5 = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]


def say(obj):
    print(json.dumps(obj), flush=True)


def main():
    os.makedirs(OUT, exist_ok=True)
    arm = Arm(torque=False)                 # opens the bus only; torque untouched
    say({"ready": True, "q": {j: round(v, 2) for j, v in arm.read().items() if j in J5}})
    i = 0
    try:
        for line in sys.stdin:
            cmd = line.strip()
            if cmd == "quit":
                break
            if cmd != "snap":
                say({"error": f"unknown command {cmd!r}"})
                continue
            t0 = time.time()
            q_before = arm.read()
            while os.path.getmtime(LATEST + "color.png") < t0 + 0.3:      # a frame taken after the request
                if time.time() - t0 > 6:
                    break
                time.sleep(0.1)
            if os.path.getmtime(LATEST + "color.png") < t0 + 0.3:
                say({"error": "the viewer is not writing frames (is live_view.py running?)"})
                continue
            shutil.copy(LATEST + "color.png", f"{OUT}/c{i:02d}.png")
            shutil.copy(LATEST + "depth.npy", f"{OUT}/d{i:02d}.npy")
            q_after = arm.read()
            moved = max(abs(q_after[j] - q_before[j]) for j in J5)
            say({"i": i, "q_deg": [round(q_after[j], 3) for j in J5], "moved_deg": round(moved, 2)})
            i += 1
    finally:
        arm.robot.bus.disconnect(disable_torque=False)


if __name__ == "__main__":
    main()
