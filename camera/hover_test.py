"""Go to the joint pose(s) in a plan JSON (lerobot degrees), hold, save a frame, return, torque off.

    ~/lerobot-env/bin/python hover_test.py plan.json [--hold 4]
"""
import argparse, json, os, shutil, time
from arm_io import Arm

ap = argparse.ArgumentParser(); ap.add_argument("plan"); ap.add_argument("--hold", type=float, default=4)
ap.add_argument("--speed", type=float, default=15); a = ap.parse_args()
plan = json.load(open(a.plan))
arm = Arm(); home = arm.read(); print("home", {k: round(v, 1) for k, v in home.items()}, flush=True)
try:
    for tgt in plan:
        q = arm.move_to(tgt, a.speed); print("at", {k: round(v, 1) for k, v in q.items()}, flush=True)
    t = time.time(); time.sleep(a.hold)
    while os.path.getmtime("/tmp/sewing_latest_color.png") < t + 0.5: time.sleep(0.1)
    shutil.copy("/tmp/sewing_latest_color.png", "/tmp/hover.png"); shutil.copy("/tmp/sewing_latest_depth.npy", "/tmp/hover_d.npy")
    json.dump(arm.read(), open("/tmp/hover_q.json", "w"))
finally:
    for tgt in reversed(plan[:-1]): arm.move_to(tgt, a.speed)
    arm.move_to(home, a.speed); arm.close(); print("home, torque off", flush=True)
