"""Move the left arm through small offsets around its current pose; at each pose save joint angles
and the viewer's latest colour + depth frame (live_view.py must be running). Ends back at start.

    ~/lerobot-env/bin/python handeye_collect.py [--out /tmp/handeye]
"""
import argparse
import json
import os
import shutil
import time

from arm_io import Arm

LATEST = "/tmp/sewing_latest_"
OFFSETS = [  # pan, lift, elbow, wrist_flex, wrist_roll (deg)
    (0, 0, 0, 0, 0), (10, 0, 0, 0, 0), (-10, 0, 0, 0, 0), (0, -8, 0, 0, 0), (0, 0, -10, 0, 0),
    (0, 0, 0, 15, 0), (0, 0, 0, -15, 0), (0, 0, 0, 0, 20), (0, 0, 0, 0, -20),
    (8, -6, -8, 10, 15), (-8, -6, 5, -10, -15), (5, 5, -5, 0, 10)]
import random
_r = random.Random(0)
# bigger, mostly upward moves (lift -, elbow - raise the arm); pan/wrist/roll both ways
BIG = [(0, 0, 0, 0, 0)] + [(_r.uniform(-25, 25), _r.uniform(-30, 3), _r.uniform(-45, 3),
                            _r.uniform(-35, 30), _r.uniform(-35, 35)) for _ in range(20)]
J5 = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]


def fresh_frame(after, dst, i):
    t0 = time.time()
    while os.path.getmtime(LATEST + "color.png") < after + 0.3:
        if time.time() - t0 > 5:
            raise RuntimeError("viewer not writing frames")
        time.sleep(0.1)
    shutil.copy(LATEST + "color.png", f"{dst}/c{i:02d}.png")
    shutil.copy(LATEST + "depth.npy", f"{dst}/d{i:02d}.npy")


ap = argparse.ArgumentParser()
ap.add_argument("--out", default="/tmp/handeye")
ap.add_argument("--speed", type=float, default=15)
ap.add_argument("--big", action="store_true")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
arm = Arm()
home = arm.read()
print("start", {k: round(v, 1) for k, v in home.items()}, flush=True)
rec = []
try:
    for i, off in enumerate(BIG if a.big else OFFSETS):
        tgt = dict(home)
        for j, o in zip(J5, off):
            tgt[j] = home[j] + o
        arm.move_to(tgt, a.speed)
        time.sleep(0.8)
        q = arm.read()
        fresh_frame(time.time(), a.out, i)
        rec.append({"i": i, "q_deg": [q[j] for j in J5]})
        print(i, [round(q[j], 1) for j in J5], flush=True)
finally:
    arm.move_to(home, a.speed)
    arm.close()
    json.dump({"home": home, "poses": rec}, open(f"{a.out}/poses.json", "w"), indent=1)
    print("back home; saved", a.out, flush=True)
