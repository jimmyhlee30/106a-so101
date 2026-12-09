"""Second calibration pass: the same hands-free data collection as calib_auto.py, but with the claw where it
will actually work, around this arm's pinch point.

    sim/.venv/bin/python camera/calib_near.py --arm left --dry    plan and draw the poses; no motor runs
    sim/.venv/bin/python camera/calib_near.py --arm left          MOVES the arm (asks first)
    sim/.venv/bin/python camera/handeye_fit.py /tmp/calib_auto_left /tmp/calib_near_left --arm left \\
        --out camera/arm_left_calib_near.json

Needs the first pass fitted today (camera/arm_<arm>_calib_new.json): it says where the cloth is, and it is checked
against the wrist tag in the current picture before anything is planned. For this pass take the support away
and lay the cloth FLAT on the table in the same spot, so the space where the pickup happens (about 7 cm up) is
empty. The claw stays at least 6 cm above the cloth, no farther from the base than just past the pinch point,
and 4 cm from whatever the depth camera sees. It cannot see hidden surfaces: look at the --dry drawing first.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from types import SimpleNamespace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "sim")]
import calib_auto  # noqa: E402
import pick_two  # noqa: E402
from pick_two import gap_check, obstacles, path_clear  # noqa: E402
import place  # noqa: E402
from guarded_server import J5  # noqa: E402

CLEAR = 0.06                 # wrist and grasp point stay this far above the cloth (m)
HEIGHT = (0.065, 0.18)       # targets, above the cloth: with it flat on the table this covers a pickup 7 cm up
GAP = 0.04                   # wrist-to-claw-tip stays this far from anything the depth camera sees
ALONG = (-0.09, 0.01)        # towards (-) or away from (+) the base, from the pinch point
ACROSS = 0.07                # sideways, either way
BEYOND = 0.03                # never farther from the base than the pinch point plus this
TILT = (0.0, 40.0)           # claw pitched down, deg
MARGIN = 3.0                 # stay this far inside the motor limits, deg
MAX_RIG_ERROR = 0.06         # wrist tag seen vs predicted by the first calibration (m)
MIN_POSES = 15
MAX_AGE_H = 12.0             # an older first-pass file is from before something may have moved


def near_poses(solve, ok, pinch, z_cloth, n=32, seed=0):
    """Joint angles around the pickup. `solve(target, tilt_deg, q_seed)` -> q or None; `ok(q)` -> bool.
    The first is the centre (3 cm short of the pinch point, 13 cm up); each next one is the closest left
    whose move from the previous stays allowed."""
    rad = np.array([pinch[0], pinch[1], 0.0]) / np.hypot(pinch[0], pinch[1])
    side = np.array([-rad[1], rad[0], 0.0])
    base = np.array([pinch[0], pinch[1], z_cloth])

    centre = solve(base - rad * 0.03 + [0, 0, 0.13], 20.0, None)
    if centre is None or not ok(centre):
        raise RuntimeError("the arm cannot reach above this pinch point: is the first calibration right?")
    rng = random.Random(seed)
    found = []
    for _ in range(40 * n):
        if len(found) >= n - 1:
            break
        target = (base + rad * rng.uniform(*ALONG) + side * rng.uniform(-ACROSS, ACROSS)
                  + [0, 0, rng.uniform(*HEIGHT)])
        q = solve(target, rng.uniform(*TILT), centre)
        if q is not None and ok(q):
            found.append(q)
    out = [centre]
    while found:
        near = sorted(range(len(found)), key=lambda i: np.abs(found[i] - out[-1]).max())
        pick = next((i for i in near if path_clear(out[-1], found[i], ok)), None)
        if pick is None:
            break
        out.append(found.pop(pick))
    if not path_clear(out[-1], out[0], ok):
        raise RuntimeError("no safe way back to the centre pose")
    if len(out) < MIN_POSES:
        raise RuntimeError(f"only {len(out)} reachable poses around the pickup (need {MIN_POSES})")
    return out


def arm_functions(m, limits, pinch, z_cloth, gap=lambda q: True):
    """solve() and ok() for near_poses, from one arm's planner module and its motors' limits."""
    reach = np.hypot(pinch[0], pinch[1]) + BEYOND
    home = np.array([0.0, 0.0, 0.0, 0.0, 0.0]) + m.DQ

    def ok(q):
        deg = np.degrees(q - m.DQ)
        for j, v, cap in zip(J5, deg, m.LIM):
            if not (limits[j][0] + MARGIN <= v <= limits[j][1] - MARGIN and abs(v) <= cap):
                return False
        m.ik.set_q(q)
        claw = m.ik.robot.get_T_world_frame("grasp_center")[:3, 3]
        wrist = m.ik.robot.get_T_world_frame("wrist_link")[:3, 3]
        return bool(min(claw[2], wrist[2]) >= z_cloth + CLEAR and np.hypot(claw[0], claw[1]) <= reach) and gap(q)

    def solve(target, tilt, seed):
        flat = np.array([target[0], target[1], 0.0]) / np.hypot(target[0], target[1])
        t = np.radians(tilt)
        finger = flat * np.cos(t) + [0, 0, -np.sin(t)]
        r = m.ik.solve(target, home if seed is None else seed, prefer_finger=finger)
        return r.q if r.pos_err <= 0.006 else None

    return solve, ok


def rig_error(m, img, dep, q, tag):
    """Distance between the wrist tag the camera sees and where the first calibration says it is (m)."""
    tags = m.cloth_markers.decode_tags(img)
    if tag not in tags:
        raise RuntimeError(f"wrist tag {tag} is not visible with the arm resting: cannot check the first calibration")
    for j, a in zip(J5, q):
        m.ik.robot.set_joint(j, float(a))
    m.ik.robot.update_kinematics()
    T = m.ik.robot.get_T_world_frame(m.C.get("tag_link", "wrist_link"))
    predicted = m.Rc @ (T[:3, :3] @ m.OFF + T[:3, 3]) + m.tc
    return float(np.linalg.norm(m.cam_pt(dep, *tags[tag]) - predicted))


def draw(m, img, approach, poses):
    import cv2

    def px(q):
        c = m.Rc @ m.ik.fk(q)[:3, 3] + m.tc
        return (int(m.FX * c[0] / c[2] + m.CX), int(m.FY * c[1] / c[2] + m.CY))

    for a, b in zip(approach, approach[1:] + poses[:1]):
        cv2.line(img, px(a), px(b), (0, 165, 255), 2, cv2.LINE_AA)
    for q in poses:
        cv2.circle(img, px(q), 4, (0, 0, 255), -1)
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", choices=["left", "right"], required=True)
    ap.add_argument("--calib", default=None, help="first-pass calibration (default arm_<arm>_calib_new.json)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--poses", type=int, default=32)
    ap.add_argument("--speed", type=float, default=10.0, help="deg/s, 1..30")
    ap.add_argument("--dry", action="store_true", help="plan and draw only; no motor runs")
    a = ap.parse_args()
    if not 1 <= a.speed <= 30:
        raise SystemExit("--speed must be between 1 and 30")
    from calib_hand import tag_quality
    import cv2

    calib = a.calib or os.path.join(HERE, f"arm_{a.arm}_calib_new.json")
    if not os.path.exists(calib):
        raise SystemExit(f"no first-pass calibration at {calib}: run calib_auto.py and handeye_fit.py first")
    age = (time.time() - os.path.getmtime(calib)) / 3600
    if age > MAX_AGE_H:
        raise SystemExit(f"{os.path.basename(calib)} was made {age:.0f} hours ago. Redo the first pass "
                         "(calib_auto.py and handeye_fit.py) before this one.")
    out = a.out or f"/tmp/calib_near_{a.arm}"
    if os.path.exists(f"{out}/poses.json") and json.load(open(f"{out}/poses.json"))["poses"]:
        raise SystemExit(f"{out} already holds a run: pass --out with a new folder")
    os.makedirs(out, exist_ok=True)
    busy = place.arm_in_use((a.arm,))
    if busy:
        raise SystemExit("someone is using that arm right now:\n" + busy)
    tag = calib_auto.TAGS[a.arm]
    m = pick_two.load(a.arm, calib)
    img, dep = pick_two.latest_picture(out)
    state = place.read_arms((a.arm,))[a.arm]
    q0 = m.to_urdf(state["q"])
    try:
        error = rig_error(m, img, dep, q0, tag)
        print(f"first calibration vs wrist tag now: {100 * error:.1f} cm")
        if error > MAX_RIG_ERROR:
            raise RuntimeError("the first calibration does not match this picture (camera or arm moved?): "
                               "redo calib_auto.py and handeye_fit.py")
        det = m.cloth_markers.detect(img, dep, m.FX)
        z_cloth = float((m.Rc.T @ (m.cam_pt(dep, *det["tags"][m.TAG_EDGE]["px"]) - m.tc))[2])
        pinch = m.ray_plane(*det["pinch"][a.arm]["pinch_px"], z_cloth)
        gap = gap_check(m, obstacles(m, dep, z_cloth), GAP)
        solve, ok = arm_functions(m, state["limits"], pinch, z_cloth, gap)
        poses = near_poses(solve, ok, pinch, z_cloth, a.poses)
        approach = pick_two.via_open(m, a.arm, poses[0], floor=z_cloth + CLEAR,
                                     reach=np.hypot(*pinch[:2]) + BEYOND)
        if not path_clear(approach[0], approach[1], gap, 30):
            raise RuntimeError("the move down from the open pose would pass too close to something")
        side = SimpleNamespace(name=a.arm, m=m, approach=approach, path=poses)
        pick_two.check_limits([side], {a.arm: state["limits"]})
    except (RuntimeError, KeyError) as e:
        raise SystemExit(f"not moving. {e}")
    picture = os.path.join(HERE, "..", f"calib_near_{a.arm}.png")
    cv2.imwrite(picture, draw(m, img, approach, poses))
    print(f"pinch point {100 * np.hypot(*pinch[:2]):.0f} cm from the base, cloth height {100 * z_cloth:.0f} cm; "
          f"{len(poses)} poses; drawing: {os.path.abspath(picture)}")
    if a.dry:
        print("dry run: nothing moved")
        return
    if input(f"The {a.arm} arm will MOVE by itself above the cloth and finish where it rests now. Cloth flat, "
             "space around the drawn points clear, hands away. type yes: ").strip().lower() != "yes":
        raise SystemExit("not moving")

    def command(q):
        return {j: float(v) for j, v in zip(J5, np.degrees(q - m.DQ))}

    arm = place.Remote(a.arm, a.speed)
    saved = []

    def snapshot(i):
        arm(op="frame")
        picture_now, depth_now = calib_auto.frame("/tmp/srv.png", "/tmp/srv_d.npy", out, f"{i:02d}")
        good, _, centre, size = tag_quality(picture_now, depth_now, 20, tag)
        if not good:
            return None
        q = arm(op="read")["q"]
        return {"i": i, "q_deg": [q[j] for j in J5], "tag_px": centre.tolist(), "tag_side_px": size}

    try:
        for q in approach:                                       # open pose first, then down to the centre
            arm(op="move", q={**command(q), "gripper": arm.q["gripper"]}, speed=a.speed)
        calib_auto.collect(arm, [command(q) for q in poses], snapshot, saved, a.speed)
    finally:
        with open(f"{out}/poses.json", "w") as f:
            json.dump({"arm": a.arm, "poses": saved}, f, indent=1)
        arm.quit()
        print(f"{len(saved)} views in {out}")
    if len(saved) < calib_auto.MIN_GOOD:
        print(f"too few (need {calib_auto.MIN_GOOD}): the wrist tag did not face the camera in enough poses")
    else:
        print(f"now fit both passes: sim/.venv/bin/python camera/handeye_fit.py /tmp/calib_auto_{a.arm} {out} "
              f"--arm {a.arm} --cloth-height {m.C.get('cloth_height_mm', 3):g} --out camera/arm_{a.arm}_calib_near.json")


if __name__ == "__main__":
    main()
