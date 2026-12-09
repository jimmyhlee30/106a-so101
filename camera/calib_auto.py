"""Automatic camera-to-arm calibration data, hands-free: the arm moves from where it rests to a fixed open
pose, visits poses around it, returns to rest. Nobody holds or poses it.

    sim/.venv/bin/python camera/calib_auto.py --arm right --dry     read the arm, list the plan; no motor runs
    sim/.venv/bin/python camera/calib_auto.py --arm right           MOVES the arm (asks first)
    sim/.venv/bin/python camera/handeye_fit.py /tmp/calib_auto_right --arm right

Start with the arm RESTING where it can safely go limp: it ends there. A picture is saved wherever the
wrist tag is readable. Motion goes through guarded_server.py (speed cap, limits, stall stop, back out
the way it came); Ctrl-C stops it. Collisions are NOT checked, so keep the space around the arm clear.
Keep the D405 viewer running, the camera fixed, and the cloth lying flat on the TABLE in view (the fit
uses it as a level table at table height, so not on a raised platform).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
_v = f"python{sys.version_info[0]}.{sys.version_info[1]}"
# the arm model library: Python 3.13 skips the .pth that adds this if macOS marks the venv hidden
sys.path.append(os.path.join(HERE, "..", "sim", ".venv", "lib", _v, "site-packages", "cmeel.prefix", "lib", _v,
                             "site-packages"))
from guarded_server import J5, LIMITS  # noqa: E402
import place  # noqa: E402

TAGS = {"left": 4, "right": 3}
# centre of the sweep for each arm. Both were run on these arms on 2026-12-07 (calib_run.py on the
# Jetson) from the folded rest pose.
OPEN = {"left": {"shoulder_pan": 20.0, "shoulder_lift": -50.0, "elbow_flex": 20.0, "wrist_flex": 0.0, "wrist_roll": 0.0},
        "right": {"shoulder_pan": -40.0, "shoulder_lift": -45.0, "elbow_flex": 60.0, "wrist_flex": -40.0,
                  "wrist_roll": 0.0}}
# largest offset from the chosen pose, degrees. Pan is the wide one: a narrow pan range makes the
# camera's tilt and the shoulder's zero error hard to tell apart.
SPREAD = {"shoulder_pan": 25.0, "shoulder_lift": 12.0, "elbow_flex": 18.0, "wrist_flex": 22.0, "wrist_roll": 35.0}
MARGIN = 3.0
MIN_GOOD = 12
MIN_CLAW_M = 0.10          # the centre pose needs the claw at least this high above the arm's base
MAX_DROP_M = 0.02          # no pose may bring the wrist or claw this much lower than the chosen one


def arm_height(side):
    """q (degrees) -> heights (m) of the wrist and the claw tip, from the arm's 3D model."""
    import numpy as np

    sys.path.insert(0, os.path.join(HERE, "..", "sim"))
    from ik import ArmIK

    ik = ArmIK()
    dq = np.zeros(5)
    if side == "left":                          # known zero offsets of that arm's calibration file
        with open(os.path.join(HERE, "arm_left_calib.json")) as f:
            dq = np.array(json.load(f)["dq_rad"])

    def height(q):
        ik.set_q(np.radians([q[j] for j in J5]) + dq)
        return tuple(float(ik.robot.get_T_world_frame(x)[2, 3]) for x in ("wrist_link", "grasp_center"))

    return height


def make_poses(chosen, limits, n, seed=0, height=None):
    """`chosen` first, then n-1 random poses around it inside the limits, ordered for short moves.
    With `height`, poses that would come down towards the table are left out."""
    rng = random.Random(seed)
    ranges = {j: (max(chosen[j] - SPREAD[j], limits[j][0] + MARGIN),
                  min(chosen[j] + SPREAD[j], limits[j][1] - MARGIN)) for j in J5}
    tight = [j for j, (lo, hi) in ranges.items() if lo > hi]
    if tight:
        raise ValueError(f"the chosen pose is past the limit of {', '.join(tight)}: move away from it")
    if height and height(chosen)[1] < MIN_CLAW_M:
        raise ValueError(f"claw too low ({100 * height(chosen)[1]:.0f} cm by the model, need "
                         f"{100 * MIN_CLAW_M:.0f})")
    floor = [h - MAX_DROP_M for h in height(chosen)] if height else None
    left = []
    for _ in range(200 * n):
        if len(left) == n - 1:
            break
        q = {j: rng.uniform(*ranges[j]) for j in J5}
        if not floor or all(h >= f for h, f in zip(height(q), floor)):
            left.append(q)
    if len(left) < n - 1:
        raise ValueError("too few poses stay clear of the table from here: choose another pose")
    out = [dict(chosen)]
    while left:
        nxt = min(left, key=lambda q: max(abs(q[j] - out[-1][j]) for j in J5))
        left.remove(nxt)
        out.append(nxt)
    return out


def collect(arm, poses, snapshot, saved, speed, sleep=time.sleep, log=print):
    """Visit each pose; `snapshot(i)` returns a record if the tag is usable there, else None.
    Records go into `saved` as they come, so a stop loses nothing. Ends back at poses[0]."""
    grip = arm.q["gripper"]
    for k, q in enumerate(poses, 1):
        arm(op="move", q={**q, "gripper": grip}, speed=speed)
        sleep(0.8)                                           # let it stop swinging
        record = snapshot(len(saved))
        if record:
            saved.append(record)
        log(f"pose {k}/{len(poses)}: {'saved' if record else 'tag not usable'}  ({len(saved)} saved)")
    arm(op="move", q={**poses[0], "gripper": grip}, speed=speed)


def frame(remote_color, remote_depth, folder, name):
    """Copy one picture from the Jetson; returns (colour image, depth in metres)."""
    import cv2
    import numpy as np

    for src, dst in ((remote_color, f"{folder}/c{name}.png"), (remote_depth, f"{folder}/d{name}.npy")):
        subprocess.run(["scp", "-q", f"{place.HOST}:{src}", dst], check=True)
    return cv2.imread(f"{folder}/c{name}.png"), np.load(f"{folder}/d{name}.npy")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", choices=list(TAGS), required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--poses", type=int, default=26)
    ap.add_argument("--speed", type=float, default=10.0, help="deg/s, 1..30")
    ap.add_argument("--min-side", type=int, default=20, help="smallest usable tag, pixels")
    ap.add_argument("--dry", action="store_true", help="read the arm and list the plan; no motor runs")
    a = ap.parse_args()
    if not 1 <= a.speed <= 30:
        raise SystemExit("--speed must be between 1 and 30")
    from calib_hand import tag_quality

    out = a.out or f"/tmp/calib_auto_{a.arm}"
    if os.path.exists(f"{out}/poses.json") and json.load(open(f"{out}/poses.json"))["poses"]:
        raise SystemExit(f"{out} already holds a run: pass --out with a new folder")
    os.makedirs(out, exist_ok=True)
    tag = TAGS[a.arm]
    busy = place.arm_in_use((a.arm,))
    if busy:
        raise SystemExit("someone is using that arm right now:\n" + busy)
    r = place.read_arms((a.arm,))[a.arm]
    rest, limits = {j: r["q"][j] for j in J5}, r["limits"]
    poses = make_poses(OPEN[a.arm], limits, a.poses, height=arm_height(a.arm))
    print("resting now:", {j: round(v) for j, v in rest.items()})
    if a.dry:
        for k, q in enumerate(poses, 1):
            print(f"  pose {k:2d}", {j: round(v) for j, v in q.items()})
        print("dry run: nothing moved")
        return
    if input(f"The {a.arm} arm will MOVE by itself and finish where it rests now. It must be resting, with the "
             "space around it clear and hands away. type yes: ").strip().lower() != "yes":
        raise SystemExit("not moving")
    arm = place.Remote(a.arm, a.speed)                       # goes limp where it started

    def snapshot(i):
        arm(op="frame")
        img, dep = frame("/tmp/srv.png", "/tmp/srv_d.npy", out, f"{i:02d}")
        ok, _, centre, side = tag_quality(img, dep, a.min_side, tag)
        if not ok:
            return None
        q = arm(op="read")["q"]
        return {"i": i, "q_deg": [q[j] for j in J5], "tag_px": centre.tolist(), "tag_side_px": side}

    saved = []
    try:
        collect(arm, poses, snapshot, saved, a.speed)
    finally:
        with open(f"{out}/poses.json", "w") as f:
            json.dump({"arm": a.arm, "poses": saved}, f, indent=1)
        arm.quit()
        print(f"{len(saved)} views in {out}")
    if len(saved) < MIN_GOOD:
        print(f"too few (need {MIN_GOOD}): the wrist tag did not face the camera in enough poses")
    else:
        print(f"now fit: sim/.venv/bin/python camera/handeye_fit.py {out} --arm {a.arm}")


if __name__ == "__main__":
    main()
