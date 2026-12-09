"""Both arms pick up the cloth at the camera's pinch points, together.

    sim/.venv/bin/python camera/pick_two.py --dry             plan and draw both arms; no motor runs
    sim/.venv/bin/python camera/pick_two.py --up 0.05         MOVES: the same motion 5 cm above the cloth
    sim/.venv/bin/python camera/pick_two.py                   MOVES: the pickup

One picture with both arms clear. Each arm's pinch point is 1.5 cm inside its edge of the cloth. Both arms
move up, come down beside their edges, and TURN ABOUT THEIR BASES so the open claws (as level as they can
reach) sweep sideways under the edges, in step (--slide: straight out from the base instead). Then they
WAIT: raise or lower each until its bottom claw touches the cloth ("lu" left up, "rd" right down, 2 mm a
time), "c" closes both together, "q" backs out. They lift together, then pull apart a few mm at a time until
the camera sees the cloth flat (--tug 0 turns that off) and hold: "t" tugs more, "r" relaxes, "lu"/"rd" move
one arm up or down to level the two (4 mm a time), ENTER sets the cloth down, opens, backs out and returns. A blocked joint or Ctrl-C stops the arms and they go back the way they came.

The cloth's edges must overhang their support. Calibrations: the newest camera/arm_<arm>_calib_near.json or
_new.json (handeye_fit.py), which must be newer than the last time the camera or an arm base moved. Each arm is driven through
guarded_server.py (copy it to ~/jimmy-so101 on the Jetson).
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "sim")]
import calib_auto  # noqa: E402
import place  # noqa: E402
from guarded_server import NUDGE, NUDGE_LIMIT  # noqa: E402

ARMS = ("left", "right")
MIN_APART = 0.08          # the two claws are never planned closer than this (m)
LIFT_STEPS = 3
LIFT_STEP = 0.015         # a long rise is solved every this far, so the claws go straight up (m)
CLOSE_BACK = 0.015        # fallback: how far outside the edge the claws come down when 3 cm is too close
TIGHT_GAP = 0.02          # --tight: the margin for the pickup moves, when nothing plans with GAP
GAP = 0.025               # wrist-to-claw-tip centre line stays this far from what the depth camera sees (m)
TUG = 0.003               # one tug: each claw moves this far away from the other (m)
TUG_MAX = 0.012           # and no farther than this in all, each (m)
FLAT = 0.004              # the cloth counts as flat when its middle is this close to the height of its ends (m)
LEVEL = 0.004             # while holding, one "lu"/"rd" moves that arm this far up or down (m)
LEVEL_MAX = 0.020         # and no farther than this either way (m)


def newest_calib(arm, folder=HERE):
    """The most recently written of this arm's fits: the two-pass one, or the single high pass."""
    paths = [os.path.join(folder, f"arm_{arm}_calib_{kind}.json") for kind in ("near", "new")]
    there = [p for p in paths if os.path.exists(p)]
    return max(there, key=os.path.getmtime) if there else paths[1]


def obstacles(m, dep, z_cloth):
    """What the depth camera sees standing above the cloth, in the base frame (the machine, the other arm),
    leaving out the arm's own base. Surfaces the camera cannot see are not in it."""
    v, u = np.mgrid[0:dep.shape[0]:3, 0:dep.shape[1]:3]
    d = dep[v, u]
    seen = (d > 0.1) & (d < 1.2)
    cam = np.stack([(u[seen] - m.CX) / m.FX * d[seen], (v[seen] - m.CY) / m.FY * d[seen], d[seen]], 1)
    p = (cam - m.tc) @ m.Rc
    p = p[(p[:, 2] > z_cloth + 0.025) & (p[:, 2] < 0.6) & (np.hypot(p[:, 0], p[:, 1]) > 0.14)]
    return solid(p)


def without_arm(m, q, points, radius=0.05):
    """`points` minus those within `radius` of the arm's own wrist-to-claw line at pose q: the camera sees the
    arm itself (its wrist and tag) standing above the cloth, and it is not an obstacle to its own start."""
    if not len(points):
        return points
    m.ik.set_q(q)
    claw, wrist = (m.ik.robot.get_T_world_frame(x)[:3, 3] for x in ("grasp_center", "wrist_link"))
    line = np.array([wrist + (claw - wrist) * s for s in np.linspace(0, 1.04, 12)])
    return points[cKDTree(line).query(points)[0] > radius]


def steady_depth(frames):
    """Per pixel, the middle value of several depth pictures; 0 unless most of them have a reading there.
    Single pictures show specks in the air over dark surfaces that come and go."""
    stack = np.where(np.asarray(frames, np.float32) > 0, frames, np.nan)
    seen = np.isfinite(stack).sum(0) > len(frames) // 2
    out = np.zeros(stack.shape[1:], np.float32)
    out[seen] = np.nanmedian(stack[:, seen], axis=0)
    return out


def solid(points, radius=0.012, neighbours=8):
    """Drop stray depth readings (specks floating off object edges): a real surface has other points close by."""
    if not len(points):
        return points
    return points[cKDTree(points).query_ball_point(points, radius, return_length=True) > neighbours]


def gap_check(m, points, gap):
    """ok(q): the line from the wrist to the claw's tip is at least `gap` from every point. The tip ends 5 mm
    past the grasp point (3D model), 1.04 times the way from the wrist."""
    if not len(points):
        return lambda q: True
    tree = cKDTree(points)

    def ok(q):
        m.ik.set_q(q)
        claw, wrist = (m.ik.robot.get_T_world_frame(x)[:3, 3] for x in ("grasp_center", "wrist_link"))
        return bool(tree.query([wrist + (claw - wrist) * s for s in np.linspace(0, 1.04, 8)])[0].min() >= gap)

    return ok


def load(arm, calib):
    """pinch_left.py set up for one arm: its planner, kinematics and camera calibration."""
    old_argv, old_calib = sys.argv, os.environ.get("CALIB")
    sys.argv, os.environ["CALIB"] = ["pinch_left", "--arm", arm], calib
    try:
        spec = importlib.util.spec_from_file_location(f"pinch_{arm}", os.path.join(HERE, "pinch_left.py"))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
    finally:
        sys.argv = old_argv
        if old_calib is None:
            os.environ.pop("CALIB")
        else:
            os.environ["CALIB"] = old_calib
    return m


def lockstep(paths):
    """{arm: [q, ...]} -> [{arm: q}, ...]; an arm with fewer waypoints stays on its last one."""
    n = max(len(p) for p in paths.values())
    return [{a: p[min(i, len(p) - 1)] for a, p in paths.items()} for i in range(n)]


def path_clear(a, b, ok, steps=30):
    """A joint-space move from a to b stays allowed all the way."""
    return all(ok(a + (b - a) * k / steps) for k in range(steps + 1))


def via_open(m, side, q_to, floor, reach=None):
    """From a folded rest: first to the open pose calib_auto.py uses (run on these arms), then straight to
    q_to. The second move must keep wrist and grasp point at or above `floor` and no farther from the base
    than `reach` (or than the open pose already is). Raises if it would not."""
    q_open = m.to_urdf(calib_auto.OPEN[side])

    def parts(q):
        m.ik.set_q(q)
        return [m.ik.robot.get_T_world_frame(x)[:3, 3] for x in ("grasp_center", "wrist_link")]

    floor = min([floor] + [p[2] - 0.005 for p in parts(q_open)])   # a start above the open pose is fine
    far = max([np.hypot(*parts(q)[0][:2]) for q in (q_open, q_to)] + ([reach] if reach else [])) + 0.02

    def ok(q):
        claw, wrist = parts(q)
        return bool(min(claw[2], wrist[2]) >= floor and np.hypot(*claw[:2]) <= far)

    if not path_clear(q_open, q_to, ok):
        raise RuntimeError("the move down from the open pose would dip too low or swing past the target")
    return [q_open, q_to]


TILTS = (0, 5, 10, 15, 20)          # deg from level, most level first
ABOVE = (0.05, 0.08, 0.11, 0.13, 0.03)  # how far above the cloth the claw starts down beside it (m)
# if the camera's pinch point does not work, the grip moves this far toward the base (m; negative: farther out,
# for an elbow at its limit; positive: nearer, for a claw tip close to the machine). Smallest shifts first.
ALONGS = (0.0, 0.02, 0.04, 0.05, 0.055, 0.06, 0.065, 0.07, 0.08)   # grip this far along the edge, away from the base, when the corner is out of reach (m)
SHIFTS = (0.0, -0.005, 0.005, -0.01, 0.01, -0.015)


def route(s, q0, start):
    """From the arm's pose now to `start`: up and over, or from a folded rest by way of the open pose."""
    try:
        return [q for _, q in s.m.plan_approach(q0, start)]
    except RuntimeError:
        return via_open(s.m, s.name, start, floor=s.m.ik.fk(start)[2, 3] - 0.01)


def plan_arm(s, det, dep, q0, opts):
    """(waypoints ending with the lift, approach) for one arm."""
    if opts.slide:
        full = s.m.plan_side(det, dep, q0, opts)
        return full, route(s, q0, full[0][1])
    last = None
    clear = (getattr(opts, "clear", None) or {}).get(s.name)    # away from the machine and the other arm
    limits = getattr(opts, "limits", None)                      # what the motors accept: part of "works"
    for tilt in TILTS if opts.tilt is None else (opts.tilt,):
        for along, shift, above in ((l, h, a) for l in ALONGS for h in SHIFTS for a in ABOVE):
            try:
                here = SimpleNamespace(**{**vars(opts), "pull": shift, "along": along})
                full = s.m.plan_swing(det, dep, q0, here, tilt, above)
                approach = route(s, q0, full[0][1])
                if limits:
                    check_limits([SimpleNamespace(name=s.name, m=s.m, approach=approach,
                                                  path=[q for _, q in full])], limits)
                if clear:
                    way = approach + [q for _, q in full]
                    names = ["approach"] * len(approach) + [name for name, _ in full]
                    for u, v, name in zip(way, way[1:], names[1:]):
                        if not path_clear(u, v, clear, 10):
                            raise RuntimeError(f"every way in passes too close to something the camera sees "
                                               f"(last: claw {tilt:g} deg, on the move to '{name}')")
                moved = "" if not shift else (f", grip {1000 * abs(shift):.0f} mm "
                                              f"{'farther from' if shift < 0 else 'nearer'} the base")
                if along:
                    moved += f", {1000 * along:.0f} mm along the edge from the corner (it is out of reach)"
                print(f"{s.name}: claw {tilt:g} deg from level, starts down {100 * above:.0f} cm above the cloth{moved}")
                return full, approach
            except RuntimeError as e:
                last = e
    raise last


def plan(sides, det, dep, joints, opts):
    """Fill in each side's .approach and .path (lists of joint angles). Raises, naming the arm, before anything
    moves if one arm has no plan or the claws would come too close to each other."""
    for s in sides:
        q0 = s.m.to_urdf(joints[s.name])
        try:
            full, s.approach = plan_arm(s, det, dep, q0, opts)
        except RuntimeError as e:
            raise RuntimeError(f"{s.name} arm: {e}")
        s.path = [q for _, q in full[:-1]]                     # start, down beside the edge, in under it
    for part in ("approach", "path"):
        steps = lockstep({s.name: getattr(s, part) for s in sides})
        steps = steps[:1] + [{n: u[n] + (v[n] - u[n]) * k / 5 for n in v}
                             for u, v in zip(steps, steps[1:]) for k in range(1, 6)]
        for step in steps:
            a, b = (s.m.Rc @ s.m.ik.fk(step[s.name])[:3, 3] + s.m.tc for s in sides)
            if np.linalg.norm(a - b) < MIN_APART:
                raise RuntimeError(f"the claws would come {100 * np.linalg.norm(a - b):.0f} cm from each other: "
                                   "check the calibrations and the cloth's position")


def check_limits(sides, limits):
    """Every planned pose against what that arm's motors accept, before anything moves."""
    for s in sides:
        for q in s.approach + s.path:
            for j, v in s.m.to_cmd(q, s.m.GRIP_OPEN).items():
                lo, hi = limits[s.name][j]
                if not lo <= v <= hi:
                    raise RuntimeError(f"{s.name} arm: {j} would need {v:.0f}, its motor allows {lo:.0f}..{hi:.0f}")


def wait_for_contact(ask, move_to_height, log=print):
    """Both claws are in, open. Returns {arm: height correction in m} when told to close, or None."""
    dz = {a: 0.0 for a in ARMS}
    while True:
        k = ask(f"left {1000 * dz['left']:+.0f} mm, right {1000 * dz['right']:+.0f} mm. Bottom claws touching?  "
                "c = close both, lu/ld = left up/down, ru/rd = right up/down, q = back out: ")
        k = k.strip().lower().replace(" ", "")
        if k == "c":
            return dz
        if k == "q":
            return None
        if len(k) != 2 or k[0] not in "lr" or k[1] not in "ud":
            continue
        arm = "left" if k[0] == "l" else "right"
        new = dz[arm] + (NUDGE if k[1] == "u" else -NUDGE)
        if abs(new) > NUDGE_LIMIT + 1e-9:
            log(f"limit reached ({1000 * NUDGE_LIMIT:.0f} mm): back out and check the calibration")
            continue
        try:
            move_to_height(arm, new)
        except ValueError as e:                                 # no joint angles for that height
            log(e)
            continue
        dz[arm] = new


def cloth_bow(m, dep, px_a, px_b):
    """How much lower the cloth's middle is than its ends (m), along the line between two of its markers.
    None if the depth camera has too little to go on."""
    heights = []
    for s in np.linspace(0.0, 1.0, 21):
        u, v = px_a + (px_b - px_a) * s
        w = dep[max(int(v) - 4, 0):int(v) + 5, max(int(u) - 4, 0):int(u) + 5]
        z = np.median(w[w > 0]) if (w > 0).any() else np.nan
        cam = np.array([(u - m.CX) / m.FX * z, (v - m.CY) / m.FY * z, z])
        heights.append((m.Rc.T @ (cam - m.tc))[2])
    h = np.array(heights)
    ends, middle = np.r_[h[:3], h[-3:]], h[6:15]
    if np.isfinite(ends).sum() < 3 or np.isfinite(middle).sum() < 5:
        return None
    return float(np.nanmedian(ends) - np.nanmedian(middle))


def tug_poses(by, held, tilted, most, limits=None):
    """[{arm: q}, ...]: both claws farther apart by TUG, 2*TUG, ... from where they hold the cloth now, each
    turning with its base so its angle to the base stays the same. Stops at the first step an arm cannot make."""
    cam = {n: by[n].m.Rc @ by[n].m.ik.fk(held[n])[:3, 3] + by[n].m.tc for n in by}
    start = {n: by[n].m.ik.fk(held[n])[:3, 3].copy() for n in by}
    away = {}
    for n in by:
        other = by[n].m.Rc.T @ (cam[next(o for o in by if o != n)] - by[n].m.tc)
        d = start[n] - other
        d[2] = 0.0
        away[n] = d / np.linalg.norm(d)
    out, q = [], dict(held)
    for k in range(1, int(round(most / TUG)) + 1):
        step = {}
        for n in by:
            point = start[n] + away[n] * TUG * k
            turn = np.arctan2(point[1], point[0]) - np.arctan2(start[n][1], start[n][0])
            c, s = np.cos(turn), np.sin(turn)
            finger = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]) @ tilted[n]
            try:
                step[n] = by[n].m.solve_axes(point, q[n], finger)
            except RuntimeError:
                return out
            if limits and any(not limits[n][j][0] <= v <= limits[n][j][1]
                              for j, v in by[n].m.to_cmd(step[n], by[n].m.GRIP_CLOSED).items()):
                return out
        out.append(step)
        q = step
    return out


def pick(sides, arms, ask, lift=0.04, speed=10.0, log=print, bow=None, tug=TUG_MAX, limits=None, place_it=None):
    """Run the pickup on connected arms ({name: guarded_server connection}). False if backed out before closing.
    `lift` is one height for both, or {arm: height above its planned grip} to bring both to the same level.
    `place_it(at)` returns the carry from the poses `at` (place_needle.carry); "g" while holding runs it."""
    by = {s.name: s for s in sides}
    now = {n: dict(a.q) for n, a in arms.items()}
    at = {}                                                     # joint angles each arm was last sent to

    def go(qs, grip, spd=speed):
        place.move_together(arms, {n: by[n].m.to_cmd(q, getattr(by[n].m, grip)) for n, q in qs.items()}, spd, now)
        at.update(qs)

    def follow(paths, grip):
        for step in lockstep(paths):
            go(step, grip)

    follow({s.name: s.approach for s in sides}, "GRIP_OPEN")    # up and over
    follow({s.name: s.path for s in sides}, "GRIP_OPEN")        # down beside the edges, in under them
    pose = {n: by[n].m.ik.fk(at[n]) for n in by}
    base = {n: T[:3, 3].copy() for n, T in pose.items()}
    finger = {n: T[:3, 0].copy() for n, T in pose.items()}

    def report():
        """Where each claw really is, from its joints, against where it was sent: arms sag under their weight."""
        for n in by:
            actual = by[n].m.ik.fk(by[n].m.to_urdf(arms[n](op="read")["q"]))[2, 3]
            log(f"{n}: grasp point {1000 * (actual - by[n].m.ik.fk(at[n])[2, 3]):+.0f} mm from the height it was sent to")

    report()

    def height(n, dz, q_from):
        try:
            return by[n].m.solve_axes(base[n] + [0, 0, dz], q_from, finger[n])
        except RuntimeError as e:
            raise ValueError(f"{n}: {e}")

    dz = wait_for_contact(ask, lambda n, d: go({n: height(n, d, at[n])}, "GRIP_OPEN", 5), log)
    if dz is None:
        return False
    lifts = {}                                                  # computed before closing: fail while still open
    rise = {n: (lift[n] - dz[n]) if isinstance(lift, dict) else lift for n in by}
    count = max(LIFT_STEPS, int(np.ceil(max(rise.values()) / LIFT_STEP - 1e-9)))
    for n in by:
        lifts[n], q = [], at[n]
        for k in range(1, count + 1):
            q = height(n, dz[n] + rise[n] * k / count, q)           # straight up: same x, y and claw angle
            lifts[n].append(q)
    touching = dict(at)
    go(touching, "GRIP_CLOSED")                                 # close both together
    follow(lifts, "GRIP_CLOSED")
    held = dict(at)
    wider = tug_poses(by, held, finger, tug, limits)
    out = 0                                                     # how many tugs the claws are apart now
    raised = {n: 0.0 for n in by}                               # and how far each was moved up to level them

    def pose(k, up):
        qs = dict(wider[k - 1] if k else held)
        for n in by:
            if up[n]:
                T = by[n].m.ik.fk(qs[n])
                qs[n] = by[n].m.solve_axes(T[:3, 3] + [0, 0, up[n]], qs[n], T[:3, 0])
                if limits and any(not limits[n][j][0] <= v <= limits[n][j][1]
                                  for j, v in by[n].m.to_cmd(qs[n], by[n].m.GRIP_CLOSED).items()):
                    raise RuntimeError(f"{n}: that is past a motor's limit")
        return qs

    def pull(k):
        nonlocal out
        go(pose(k, raised), "GRIP_CLOSED", 5)
        out = k

    def curve():
        b = bow(at) if bow else None
        if b is not None:
            log(f"claws {1000 * TUG * out:.0f} mm wider each: the middle hangs {1000 * b:+.0f} mm below the ends")
        return b

    b = curve()
    while b is not None and b > FLAT and out < len(wider):
        pull(out + 1)
        b = curve()
    way = None
    while True:
        k = ask((f"g = carry it to the needle.  " if place_it else "") + f"Holding the cloth, claws {1000 * TUG * out:.0f} mm wider each, left {1000 * raised['left']:+.0f} mm, "
                f"right {1000 * raised['right']:+.0f} mm.  t = tug more, r = relax, lu/ld = left up/down, "
                "ru/rd = right up/down, ENTER = set it down: ").strip().lower().replace(" ", "")
        if k in ("lu", "ld", "ru", "rd"):
            n = "left" if k[0] == "l" else "right"
            new = {**raised, n: raised[n] + (LEVEL if k[1] == "u" else -LEVEL)}
            if abs(new[n]) > LEVEL_MAX + 1e-9:
                log(f"limit reached ({1000 * LEVEL_MAX:.0f} mm)")
                continue
            try:
                target = pose(out, new)                         # solved before moving: a failure keeps the hold
            except RuntimeError as e:
                log(e)
                continue
            go(target, "GRIP_CLOSED", 5)
            raised.update(new)
        elif k == "g" and place_it:
            try:
                way = place_it(dict(at))
            except RuntimeError as e:
                log(f"not carrying it: {e}")
                continue
            break
        elif k == "t" and out < len(wider):
            pull(out + 1)
        elif k == "r" and out:
            pull(out - 1)
        elif k in ("t", "r"):
            log("no further in that direction")
            continue
        else:
            break
        curve()
    if way:
        start = dict(at)

        def run(steps, grip):
            for step in steps:
                go(step, grip, min(speed, 8.0))

        def undo(steps):
            for step in steps[::-1][1:] + [start]:
                go(step, "GRIP_CLOSED", min(speed, 8.0))

        run(way["over"], "GRIP_CLOSED")
        done = list(way["over"])
        k = ask("In front of the needle. Is the presser foot UP and the way clear?  "
                "ENTER = slide in and set it down, b = bring it back: ").strip().lower()
        if k != "b":
            run(way["in"], "GRIP_CLOSED")
            done += way["in"]
            k = ask("At the needle. ENTER = open and leave it there, b = bring it back: ").strip().lower()
        if k != "b":
            go(dict(at), "GRIP_OPEN", 5)                            # let go where it is
            run(way["leave"], "GRIP_OPEN")                          # out sideways, from under the cloth
            run(way["home"], "GRIP_OPEN")                           # up, back, and to the first approach pose
            return True                                             # the server retraces from there to rest
        undo(done)                                                  # back the way it came, still holding
    if any(raised.values()):                                    # level again, then relax, before lowering
        raised.update({n: 0.0 for n in by})
        go(pose(out, raised), "GRIP_CLOSED", 5)
    while out:
        pull(out - 1)
    follow({n: lifts[n][::-1][1:] + [touching[n]] for n in by}, "GRIP_CLOSED")
    go(touching, "GRIP_OPEN")
    follow({s.name: s.path[::-1] for s in sides}, "GRIP_OPEN")  # back out the way it came in, then up
    follow({s.name: s.approach[::-1] for s in sides}, "GRIP_OPEN")
    return True


def pixel_of(m, q):
    c = m.Rc @ m.ik.fk(q)[:3, 3] + m.tc
    return np.array([m.FX * c[0] / c[2] + m.CX, m.FY * c[1] / c[2] + m.CY])


def prepare_place(sides, img, steady, limits):
    """Before anything moves: how far each arm must rise to reach needle level, and proof that the whole carry
    works from there. Returns (lift per arm, place_it for pick())."""
    import json

    import needle_tag
    import place_needle

    if not os.path.exists(needle_tag.SAVED):
        raise RuntimeError("set the needle point first: needle_tag.py set --needle u,v")
    with open(needle_tag.SAVED) as f:
        in_tag = np.array(json.load(f)["needle_in_tag_m"])
    M = {s.name: s.m for s in sides}
    geo = place_needle.geometry(M, img, steady, in_tag)
    lift, top, obs = {}, {}, {}
    for s in sides:
        m = s.m
        z_cloth = float((m.Rc.T @ (m.cam_pt(steady, *geo["det"]["tags"][m.TAG_EDGE]["px"]) - m.tc))[2])
        obs[s.name] = obstacles(m, steady, z_cloth)
        T = m.ik.fk(s.path[-1])
        plate = float((m.Rc.T @ (geo["needle"] - m.tc))[2])
        lift[s.name] = plate + place_needle.SET_DOWN + place_needle.LEVEL_OVER - T[2, 3]
        if not 0.02 <= lift[s.name] <= 0.15:
            raise RuntimeError(f"{s.name} arm would have to rise {100 * lift[s.name]:.0f} cm: check the needle point")
        q = s.path[-1]
        clear = gap_check(m, obs[s.name], GAP)
        for k in range(1, 8):
            try:
                new = m.solve_axes(T[:3, 3] + [0, 0, lift[s.name] * k / 7], q, T[:3, 0])
            except RuntimeError:
                raise RuntimeError(f"{s.name} arm cannot rise straight up to needle level from this grip")
            if not path_clear(q, new, clear, 4):
                raise RuntimeError(f"{s.name} arm would pass too close to something while rising")
            q = new
        top[s.name] = q
    home = {s.name: s.approach[0] for s in sides}

    def place_it(at):
        return place_needle.carry(M, geo, at, home, obs, limits)

    place_it(top)                                               # raises now rather than with the cloth in the air
    return lift, place_it


def draw(sides, img):
    import cv2

    for s, colour in zip(sides, ((0, 0, 255), (0, 200, 0))):
        pts = []
        for q in s.path:
            c = s.m.Rc @ s.m.ik.fk(q)[:3, 3] + s.m.tc
            pts.append((int(s.m.FX * c[0] / c[2] + s.m.CX), int(s.m.FY * c[1] / c[2] + s.m.CY)))
        for a, b in zip(pts, pts[1:]):
            cv2.line(img, a, b, colour, 1, cv2.LINE_AA)
        cv2.circle(img, pts[-1], 6, colour, -1)
        cv2.putText(img, f"{s.name} grip", (pts[-1][0] - 40, pts[-1][1] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    colour, 2)
    return img


def latest_picture(folder):
    """The viewer's newest colour and depth images, copied here. Refuses a stale one."""
    import cv2

    os.makedirs(folder, exist_ok=True)
    remote = ("age=$(( $(date +%s) - $(stat -c %Y /tmp/sewing_latest_color.png) )); "
              "if [ $age -gt 10 ]; then echo \"the camera picture is $age s old: start live_view.py\" >&2; exit 1; fi; "
              "cd ~/sewing/camera && cp /tmp/sewing_latest_color.png /tmp/srv.png && "
              ".venv/bin/python -B -c \"import numpy as np; "
              "np.save('/tmp/srv_d.npy', np.load('/tmp/sewing_latest_depth.npy').astype(np.float32))\"")
    if subprocess.run(["ssh", place.HOST, remote]).returncode != 0:
        raise SystemExit("no usable camera picture")
    subprocess.run(["scp", "-q", f"{place.HOST}:/tmp/srv.png", f"{place.HOST}:/tmp/srv_d.npy", folder], check=True)
    return cv2.imread(os.path.join(folder, "srv.png")), np.load(os.path.join(folder, "srv_d.npy"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry", action="store_true", help="plan and draw only; no motor runs")
    ap.add_argument("--up", type=float, default=0.0, help="run everything this much higher (m, 0..0.08)")
    ap.add_argument("--lift", type=float, default=0.04)
    ap.add_argument("--place", action="store_true",
                    help="rise to needle level, tug, then carry the cloth to the needle (needs needle_tag.py set)")
    ap.add_argument("--tug", type=float, default=TUG_MAX,
                    help="after lifting, pull the claws apart up to this far each until the cloth is flat (m, 0..0.02)")
    ap.add_argument("--tight", action="store_true",
                    help=f"plan the pickup with a {1000 * TIGHT_GAP:.0f} mm margin to the machine and other arm instead "
                         f"of {1000 * GAP:.0f}: a claw may brush them (arm error is 1-2 cm). Keep a finger on Ctrl-C")
    ap.add_argument("--deeper", type=float, default=0.015,
                    help="go this much further in than the camera's pinch points, which are 1.5 cm in (m, 0..0.03)")
    ap.add_argument("--slide", action="store_true", help="slide straight out from the base instead of turning it")
    ap.add_argument("--tilt", type=float, default=None, help="claw angle, deg (default: as level as reachable, 0..20)")
    ap.add_argument("--speed", type=float, default=10.0, help="deg/s, 1..30")
    for arm in ARMS:
        ap.add_argument(f"--{arm}-calib", default=newest_calib(arm))
    ap.add_argument("--out", default=os.path.join(HERE, "..", "pick_two_plan.png"))
    a = ap.parse_args()
    if not 0 <= a.tug <= 0.02:
        raise SystemExit("--tug must be 0..0.02")
    if not 0 <= a.deeper <= 0.03:
        raise SystemExit("--deeper must be 0..0.03")
    if not 0 <= a.up <= 0.08 or not 1 <= a.speed <= 30 or not 0 < a.lift <= 0.10:
        raise SystemExit("--up must be 0..0.08, --lift up to 0.10 and --speed 1..30")
    calibs = {n: getattr(a, f"{n}_calib") for n in ARMS}
    for n, path in calibs.items():
        if not os.path.exists(path):
            raise SystemExit(f"no calibration for the {n} arm at {path}: run calib_auto.py and handeye_fit.py")
        print(f"{n} calibration: {os.path.basename(path)}, made {time.ctime(os.path.getmtime(path))}")
    import cv2

    busy = place.arm_in_use(ARMS)
    if busy:
        raise SystemExit("an arm is being used right now:\n" + busy)
    sides = [SimpleNamespace(name=n, m=load(n, calibs[n])) for n in ARMS]
    img, dep = latest_picture(os.path.join(os.environ.get("TMPDIR", "/tmp"), "pick_two"))
    det = sides[0].m.cloth_markers.detect(img, dep, sides[0].m.FX)
    tags = (det or {}).get("tags") or {}
    missing = [f"tag {s.m.TAG_EDGE} ({s.name} side)" for s in sides if not tags.get(s.m.TAG_EDGE)]
    if missing:
        dark = float(np.asarray(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)).mean())
        raise SystemExit(f"not moving. The camera cannot see {' or '.join(missing)} on the cloth"
                         + (f": the picture is very dark (brightness {dark:.0f} of 255), turn the room lights on"
                            if dark < 40 else ": lay the cloth flat with its markers uncovered"))
    state = place.read_arms(ARMS)
    opts = SimpleNamespace(tilt=a.tilt, jaw_z=None, back=0.03, up=a.up, lift=a.lift, slide=a.slide, deeper=a.deeper,
                           limits={n: r["limits"] for n, r in state.items()})
    frames = [dep]
    for _ in range(4):
        time.sleep(1.2)                                         # the viewer writes about one picture a second
        frames.append(latest_picture(os.path.join(os.environ.get("TMPDIR", "/tmp"), "pick_two"))[1])
    steady = steady_depth(frames)
    opts.clear = {}
    for s in sides:
        z = float((s.m.Rc.T @ (s.m.cam_pt(dep, *det["tags"][s.m.TAG_EDGE]["px"]) - s.m.tc))[2])
        own = without_arm(s.m, s.m.to_urdf(state[s.name]["q"]), obstacles(s.m, steady, z))
        opts.clear[s.name] = gap_check(s.m, own, TIGHT_GAP if a.tight else GAP)
    try:
        try:
            plan(sides, det, dep, {n: r["q"] for n, r in state.items()}, opts)
        except RuntimeError as e:
            if "too close" not in str(e):
                raise
            print(f"{e}\ntrying again with the claws coming down {1000 * CLOSE_BACK:.0f} mm outside the edges "
                  f"instead of {1000 * opts.back:.0f} mm (slow): check they pass UNDER the cloth", flush=True)
            opts.back = CLOSE_BACK
            plan(sides, det, dep, {n: r["q"] for n, r in state.items()}, opts)
        check_limits(sides, {n: r["limits"] for n, r in state.items()})
    except RuntimeError as e:
        raise SystemExit(f"not moving. {e}")
    lift, place_it = a.lift, None
    if a.place:
        try:
            lift, place_it = prepare_place(sides, img, steady, opts.limits)
        except RuntimeError as e:
            raise SystemExit(f"not moving. {e}")
        print("carry to the needle planned: both rise "
              + ", ".join(f"{n} {100 * h:.1f} cm" for n, h in lift.items()) + ", straight up")
    cv2.imwrite(a.out, draw(sides, img))
    print("both arms planned; drawing saved:", os.path.abspath(a.out))
    if a.dry:
        print("dry run: nothing moved")
        return
    unmeasured = [s.name for s in sides if not s.m.C.get("wrist_measured")]
    if unmeasured:
        print(f"WARNING: wrist offsets are not measured for the {' and '.join(unmeasured)} arm: "
              "a claw can be several cm off. Watch it, and press Ctrl-C if it heads wrong.")
    question = ("Both arms will MOVE. Hands clear, calibrations made since the camera last moved"
                + ("" if a.up else ", empty space under BOTH edges, and a raised run (--up) ended at the right spots")
                + "? type yes: ")
    if input(question).strip().lower() != "yes":
        raise SystemExit("not moving")
    def bow(at):
        """The cloth's curve from fresh pictures, between the two claws, or None. A camera problem must not end
        the hold. Measured between where the claws are, since a claw can hide a marker."""
        folder = os.path.join(os.environ.get("TMPDIR", "/tmp"), "pick_two")
        try:
            time.sleep(1.5)
            shots = []
            for _ in range(3):
                shots.append(latest_picture(folder))
                time.sleep(0.8)
            pa, pb = (pixel_of(s.m, at[s.name]) for s in sides)
            ends = pa + (pb - pa) * 0.12, pb + (pa - pb) * 0.12          # just inside each claw
            return cloth_bow(sides[0].m, steady_depth([d for _, d in shots]), *ends)
        except (Exception, SystemExit) as e:                    # noqa: BLE001
            print("cannot measure the curve:", e)
            return None

    arms = {}
    try:
        for n in ARMS:
            arms[n] = place.Remote(n, a.speed)
        pick(sides, arms, input, lift=lift, speed=a.speed, bow=bow, tug=a.tug, limits=opts.limits, place_it=place_it)
    finally:
        for arm in arms.values():
            arm.quit()


if __name__ == "__main__":
    main()
