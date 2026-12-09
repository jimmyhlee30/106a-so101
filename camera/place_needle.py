"""How both arms carry the held cloth to the needle. Run on its own it only PLANS (nothing connects to an arm);
pick_two.py --place uses carry() to do it for real.

    sim/.venv/bin/python camera/place_needle.py                           newest picture from the viewer
    sim/.venv/bin/python camera/place_needle.py --image c.png --depth d.npy

Take the picture with both arms clear and the cloth where the pickup will find it. The claws start where
pick_two.py would hold the cloth (same pinch points, same --deeper) and lifted; then they rise above the
plate BEFORE going forward, carry the cloth in while turning it square to the machine, come down in front of
the needle, slide in so the needle is 1.5 cm inside the leading edge, set it down, and leave sideways. The needle comes from needle_tag.py (set it first). Each waypoint is solved for both arms and
checked against what the depth camera sees of the machine. Writes place_needle_plan.png.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
from contextlib import redirect_stdout

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "sim")]
import needle_tag  # noqa: E402
import pick_two  # noqa: E402
import place_cam  # noqa: E402

LIFT = 0.04               # where pick_two.py holds it
SET_DOWN = 0.027          # grasp point above the plate at the end: the lower claw reaches 22 mm below it
INSET = 0.015             # the needle this far inside the cloth's leading edge
OVER = 0.06               # plan-only drawing: travel this far above the plate
LEVEL_OVER = 0.01         # for the real carry: rise to this far above the set-down height, no higher
ONTO = ("in", "down", "out", "away")    # moves made ON the bed: its flat top is not an obstacle for these
BED_UP = 0.012            # during them, only what stands more than this above the plate counts (m)
BACK_OUT = 0.09           # after letting go, come back this far out from under the machine's arm before rising
CLEAR_UP = 0.03           # then rise this much more on the way back
SHORT_SIDES = (0.035, 0.030)   # fallbacks when the machine is too near for the full sideways exit
SIDE = 0.045              # leave this far sideways, to get the lower claw out from under the cloth
TILTS = (0, 5, 10, 15, 20, 30, 45)
STEP = 0.02               # a straight move is solved every this far (m)


def fill_in(points, step=STEP):
    """[(name, point)] with extra points so no straight piece is longer than `step`."""
    out = [points[0]]
    for (_, a), (name, b) in zip(points, points[1:]):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / step)))
        out += [(name, a + (b - a) * k / n) for k in range(1, n + 1)]
    return out


def route(held, needle, frame, ahead, lead, over=OVER, side=SIDE):
    """{arm: [(name, point)]} from the lifted grips (camera frame) to the needle and away. `frame` columns:
    along the machine, away from the camera, up. Both arms have the same steps."""
    x, f, z = frame.T
    mid = np.mean(list(held.values()), axis=0)
    spot = mid + ahead * (lead - INSET)                        # the bit of cloth that belongs under the needle
    flat = place_cam.unit(ahead - (ahead @ z) * z)
    angle = np.arctan2(np.cross(flat, f) @ z, flat @ f)        # the turn that squares the cloth to the machine
    goal = needle + z * SET_DOWN
    height = needle @ z + over

    def at_height(p):
        return p + z * (height - p @ z)

    def carried(p, share, target):
        """Where claw point p goes when the cloth's needle spot is taken to `target`, turned by `share`."""
        return target + Rot.from_rotvec(z * angle * share).apply(p - spot)

    out = {}
    for arm, p in held.items():
        start = at_height(spot)
        front = at_height(goal - f * 0.05)
        pts = [("held", p), ("rise", at_height(p))]
        pts += [(f"travel{k}", carried(p, k / 4, start + (front - start) * k / 4)) for k in (1, 2, 3, 4)]
        pts += [("before", carried(p, 1, goal - f * 0.05 + z * 0.01)), ("in", carried(p, 1, goal + z * 0.005)),
                ("down", carried(p, 1, goal))]
        end = pts[-1][1]
        sideways = x if (end - needle) @ x > 0 else -x
        pts += [("out", end + sideways * side), ("away", end + sideways * side + z * 0.03)]
        out[arm] = pts
    return out


def solve_path(m, points_cam, q_from, tilts=TILTS, start_tilt=0):
    """Joint angles along camera-frame points, the claw pointing away from its base, easing toward level (5 deg
    a point at most when it can).
    Returns ([(name, q, tilt)], None) or (what was solved, name of the first point out of reach)."""
    out, q, was = [], q_from, start_tilt
    for name, p_cam in points_cam:
        p = m.Rc.T @ (p_cam - m.tc)
        rad = np.array([p[0], p[1], 0.0]) / np.hypot(p[0], p[1])
        for tilt in sorted(tilts, key=lambda c: (abs(c - max(was - 5, 0)), c)):
            t = np.radians(tilt)
            try:
                new = m.solve_axes(p, q, rad * np.cos(t) + np.array([0, 0, -np.sin(t)]))
            except RuntimeError:
                continue
            if np.degrees(np.abs(new - q)).max() > 40 and out:
                continue                                      # the same point, but by flipping the arm: no
            q, was = new, tilt
            out.append((name, q, tilt))
            break
        else:
            return out, name
    return out, None


def closest(m, path, tree):
    """(smallest distance from the wrist-to-tip line to anything in `tree`, at which waypoint)."""
    best, where = np.inf, None
    for (_, a, _), (name, b, _) in zip(path, path[1:]):
        for k in np.linspace(0, 1, 6):
            m.ik.set_q(a + (b - a) * k)
            claw, wrist = (m.ik.robot.get_T_world_frame(x)[:3, 3] for x in ("grasp_center", "wrist_link"))
            d = tree.query([wrist + (claw - wrist) * s for s in np.linspace(0, 1.04, 8)])[0].min()
            if d < best:
                best, where = float(d), name
    return best, where


def grips(m, det, dep, deeper):
    """Where this arm holds the cloth, before lifting, in the camera frame."""
    p = det["pinch"][m.ARM]
    z = float((m.Rc.T @ (m.cam_pt(dep, *det["tags"][m.TAG_EDGE]["px"]) - m.tc))[2])
    edge, pinch = m.ray_plane(*p["edge_px"], z), m.ray_plane(*p["pinch_px"], z)
    out = edge - m.ray_plane(*det["tags"][m.TAG_OTHER]["px"], z)
    out[2] = 0
    out /= np.linalg.norm(out)
    if deeper:
        pinch, _ = m.turn_further(pinch, out, float(np.linalg.norm((pinch - edge)[:2])), deeper)
    return m.Rc @ pinch + m.tc


def geometry(M, img, dep, in_tag):
    """What the carry needs from the picture taken before anything moves (camera frame)."""
    det = M["left"].cloth_markers.detect(img, dep, M["left"].FX)
    corners = needle_tag.corners_in(img)
    needle = needle_tag.locate(corners, dep, in_tag)
    up = place_cam.unit(sum(m.Rc[:, 2] for m in M.values()))           # both bases stand on the table
    R9, t9 = needle_tag.tag_pose(corners, dep)
    frame = place_cam.machine_frame(t9, R9[:, 0], up)
    m = M["left"]
    tags = {k: v["px"] for k, v in det["tags"].items()}
    far, near = (np.mean([m.cam_pt(dep, *tags[k]) for k in ks if k in tags], axis=0) for ks in ((5, 7), (6, 8)))
    z = float((m.Rc.T @ (far - m.tc))[2])
    ys, xs = np.nonzero(det["mask"])
    cloth = np.array([m.Rc @ m.ray_plane(u, v, z) + m.tc for u, v in zip(xs[::25], ys[::25])])
    return {"needle": needle, "frame": frame, "up": up, "ahead": far - near, "cloth": cloth, "det": det}


def ahead_of(geo, held):
    """Which way the cloth leads, and how far its edge is beyond the middle of the two grips."""
    up = geo["up"]
    across = place_cam.unit(held["right"] - held["left"])
    ahead = geo["ahead"]
    ahead = place_cam.unit(ahead - (ahead @ up) * up - (ahead @ across) * across)
    mid = (held["left"] + held["right"]) / 2
    return ahead, float(np.percentile((geo["cloth"] - mid) @ ahead, 99.5))


def together(paths):
    """fill_in for both arms at once, so each step of one is the same step of the other."""
    arms = list(paths)
    out = {a: [paths[a][0]] for a in arms}
    for i in range(1, len(paths[arms[0]])):
        n = max(1, max(int(np.ceil(np.linalg.norm(paths[a][i][1] - paths[a][i - 1][1]) / STEP)) for a in arms))
        for a in arms:
            (_, p), (name, q) = paths[a][i - 1], paths[a][i]
            out[a] += [(name, p + (q - p) * k / n) for k in range(1, n + 1)]
    return out


def carry(M, geo, at, home, obstacles, limits=None, log=print):
    """_carry with the full sideways exit, or the widest shorter one that passes."""
    first = None
    for side in (SIDE, *SHORT_SIDES):
        try:
            way = _carry(M, geo, at, home, obstacles, limits, side)
        except RuntimeError as e:
            first = first or e
            if "'out'" not in str(e) and "'away'" not in str(e):
                raise
            continue
        if side != SIDE:
            log(f"note: the claws will leave only {1000 * side:.0f} mm sideways (the machine is near): they may "
                "nudge the cloth's edge")
        return way
    raise first


def _carry(M, geo, at, home, obstacles, limits, side):
    """The motion from where the claws hold the cloth now (`at`: {arm: q}, already up at needle level) to the
    needle, and from there back to `home` ({arm: q}). Returns {"over": steps, "in": steps, "leave": steps,
    "home": steps}, each a list of {arm: q}. Raises RuntimeError, before anything moves, if a point is out of
    reach, past a motor's limit, too close to something seen, or the claws too close together."""
    held = {n: M[n].Rc @ M[n].ik.fk(at[n])[:3, 3] + M[n].tc for n in M}
    ahead, lead = ahead_of(geo, held)
    z = geo["frame"][:, 2]
    full = together(route(held, geo["needle"], geo["frame"], ahead, lead, over=SET_DOWN + LEVEL_OVER, side=side))
    names = [name for name, _ in full["left"]]
    cut = len(names) - 1 - names[::-1].index("before")               # stop here and ask: next is over the bed
    stop = len(names) - 1 - names[::-1].index("down")
    for a, b in zip(full["left"], full["right"]):
        if np.linalg.norm(a[1] - b[1]) < pick_two.MIN_APART:
            raise RuntimeError("the claws would come too close to each other")

    solved = {}
    for n, m in M.items():
        T = m.ik.fk(at[n])
        tilt = float(np.degrees(np.arcsin(np.clip(-T[2, 0], -1, 1))))
        end = full[n][-1][1]
        front = end - geo["frame"][:, 1] * BACK_OUT                   # level first: the machine is overhead
        back = held[n] + z * (end @ z + CLEAR_UP - held[n] @ z)       # above where it came from
        way = full[n][1:] + fill_in([("away", end), ("clear", front), ("back", back)])[1:]
        path, stuck = solve_path(m, way, at[n], start_tilt=tilt)
        if stuck:
            raise RuntimeError(f"{n} arm cannot reach the '{stuck}' part of the way to the needle")
        qs = [q for _, q, _ in path] + [home[n]]
        clear = pick_two.gap_check(m, obstacles[n], pick_two.GAP)
        plate = float((m.Rc.T @ (geo["needle"] - m.tc))[2])
        tall = obstacles[n][obstacles[n][:, 2] > plate + BED_UP] if len(obstacles[n]) else obstacles[n]
        onto = pick_two.gap_check(m, tall, pick_two.GAP)
        labels = [nm for nm, _ in way] + ["home"]
        for u, v, name in zip([at[n]] + qs, qs, labels):
            if not pick_two.path_clear(u, v, onto if name in ONTO else clear, 6):
                raise RuntimeError(f"{n} arm would pass too close to the machine on the '{name}' part")
        if limits:
            for q in qs:
                for j, v in m.to_cmd(q, m.GRIP_OPEN).items():
                    lo, hi = limits[n][j]
                    if not lo <= v <= hi:
                        raise RuntimeError(f"{n} arm: {j} would need {v:.0f}, its motor allows {lo:.0f}..{hi:.0f}")
        solved[n] = qs

    def steps(a, b):
        return [{n: solved[n][i] for n in M} for i in range(a, b)]

    # full[n][1:] is solved[n][0:]: index i in `names` is solved index i - 1
    return {"over": steps(0, cut), "in": steps(cut, stop), "leave": steps(stop, len(names) - 1),
            "home": steps(len(names) - 1, len(solved["left"]))}


def targets(M, img, dep, in_tag, deeper):
    """Plan-only: {arm: [(name, point in the camera frame)]} and a few numbers to report."""
    geo = geometry(M, img, dep, in_tag)
    det, needle, up = geo["det"], geo["needle"], geo["up"]
    held = {n: grips(m, det, dep, deeper) for n, m in M.items()}
    ahead, lead = ahead_of(geo, held)
    paths = route({n: p + up * LIFT for n, p in held.items()}, needle, geo["frame"], ahead, lead)
    info = {"apart": float(np.linalg.norm(held["right"] - held["left"])), "lead": lead, "needle": needle,
            "z_cloth": {n: float((M[n].Rc.T @ (held[n] - M[n].tc))[2]) for n in M}}
    return paths, info


def check(M, paths, dep, info):
    """Solve and check both arms. Returns {arm: dict(path, stuck, gap, gap_at, tilt)} and the closest the two
    claws come."""
    out = {}
    for n, m in M.items():
        q = m.DQ.copy()
        path, stuck = solve_path(m, fill_in(paths[n]), q)
        pts = pick_two.obstacles(m, dep, info["z_cloth"][n])       # the machine, its bed included
        gap, at = closest(m, path, cKDTree(pts)) if len(pts) and len(path) > 1 else (np.inf, None)
        out[n] = {"path": path, "stuck": stuck, "gap": gap, "gap_at": at,
                  "tilt": max((t for _, _, t in path), default=0)}
    pairs = zip(fill_in(paths["left"]), fill_in(paths["right"]))
    apart = min(float(np.linalg.norm(a[1] - b[1])) for a, b in pairs)
    return out, apart


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image")
    ap.add_argument("--depth")
    ap.add_argument("--deeper", type=float, default=0.015)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "place_needle_plan.png"))
    a = ap.parse_args()
    import cv2

    if not os.path.exists(needle_tag.SAVED):
        raise SystemExit("set the needle point first: needle_tag.py set --needle u,v")
    with open(needle_tag.SAVED) as f:
        in_tag = np.array(json.load(f)["needle_in_tag_m"])
    with redirect_stdout(io.StringIO()):
        M = {n: pick_two.load(n, pick_two.newest_calib(n)) for n in pick_two.ARMS}
    if a.image:
        img, dep = cv2.imread(a.image), np.load(a.depth)
    else:
        img, _, dep = needle_tag.pictures(os.path.join(os.environ.get("TMPDIR", "/tmp"), "place_needle"))
    try:
        paths, info = targets(M, img, dep, in_tag, a.deeper)
    except RuntimeError as e:
        raise SystemExit(str(e))
    result, apart = check(M, paths, dep, info)
    print(f"claws hold {100 * info['apart']:.1f} cm apart, the cloth reaches {100 * info['lead']:.1f} cm ahead of "
          f"them; closest the two claws come: {100 * apart:.1f} cm")
    good = apart >= pick_two.MIN_APART
    for n, r in result.items():
        reach = "every point reachable" if not r["stuck"] else f"OUT OF REACH from '{r['stuck']}'"
        near = "" if r["gap"] == np.inf else f"; comes within {100 * r['gap']:.1f} cm of the machine at '{r['gap_at']}'"
        print(f"{n}: {reach}, claw up to {r['tilt']} deg nose-down{near}")
        good = good and not r["stuck"] and r["gap"] >= pick_two.GAP
    print("PLAN OK" if good else "NOT SAFE TO RUN as planned")
    shot = img.copy()
    for n, colour in zip(pick_two.ARMS, ((0, 0, 255), (0, 200, 0))):
        pts = [needle_tag.pixel(p).astype(int) for _, p in fill_in(paths[n])]
        for u, v in zip(pts, pts[1:]):
            cv2.line(shot, tuple(map(int, u)), tuple(map(int, v)), colour, 2, cv2.LINE_AA)
        cv2.circle(shot, tuple(map(int, needle_tag.pixel(dict(paths[n])["down"]))), 6, colour, -1)
    cv2.drawMarker(shot, tuple(map(int, needle_tag.pixel(info["needle"]))), (0, 255, 255), cv2.MARKER_CROSS, 16, 2)
    cv2.imwrite(a.out, shot)
    print("drawing:", os.path.abspath(a.out))


if __name__ == "__main__":
    main()
