"""Plan how both arms carry the cloth under the needle, from one camera picture. No taught poses.
PLAN ONLY for now: it reports the targets and whether each arm can reach them. It moves nothing.

    sim/.venv/bin/python camera/place_cam.py                  newest picture from the Jetson viewer
    sim/.venv/bin/python camera/place_cam.py --image c.png --depth d.npy

Needle: found from tag 9 on the machine head plus the fixed offset NEEDLE_IN_TAG (measured once from
the camera; tag and needle are on the same rigid machine). Cloth: tags 5-8 give its plane and
direction, the pinch points are where the claws hold it, its outline gives the leading edge. The claws'
targets put the needle `inset` inside the leading edge, midway between the claws, cloth square to the
machine. Each arm's path is then expressed in its own base frame with its camera calibration, so the
plan is only as accurate as those calibrations. The presser-foot lever is not visible to the camera and
is not planned here.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import numpy as np
from scipy.spatial.transform import Rotation as Rot

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "sim")]
J5 = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
# needle hole at plate level in the machine frame of tag 9: (along the tag's top edge, away from the
# camera, up), metres. Measured 2026-12-07 from the camera.
NEEDLE_IN_TAG = np.array([0.012, 0.054, -0.123])
# which way is up, in the camera's coordinates. Measured 2026-12-07 from the cloth lying flat (agrees
# with both arm calibrations to ~4 deg). Fixed because the cloth tilts as soon as a claw touches it and
# the arms hide most of the table. Measure again if the camera moves.
UP_IN_CAMERA = np.array([-0.002, -0.771, -0.637])
SET_DOWN = 0.018          # grasp centre above the plate: the lower claw is that deep when level
CLEAR = 0.05              # travel height above the pickup and the plate
INSET = 0.015             # needle this far inside the cloth's leading edge
TILTS = (0, 10, 20, 30, 45)
CALIBS = {"left": os.path.join(HERE, "arm_left_calib.json"), "right": os.path.join(HERE, "arm_right_calib_new.json")}


def unit(v):
    return v / np.linalg.norm(v)


def machine_frame(tag_centre, tag_edge, up):
    """Columns: x along the machine (tag's top edge, left to right), f away from the camera, z up."""
    z = unit(up)
    x = unit(tag_edge - (tag_edge @ z) * z)
    f = np.cross(z, x)
    if f @ tag_centre < 0:                       # camera is at the origin: "away" has positive dot
        f = -f
    return np.column_stack([x, f, z])


def carry_targets(pinch, needle, M, lead_dir, lead, inset=INSET, set_down=SET_DOWN):
    """pinch: {side: point} now (camera frame). Returns {side: [(name, point)]}: lift, travel, slide in
    under the foot, lower, then pull each claw out sideways and up. Both arms use the same step names."""
    x, f, z = M.T
    mid = np.mean(list(pinch.values()), axis=0)
    spot = mid + lead_dir * (lead - inset)                       # cloth point that belongs under the needle
    a = unit(lead_dir - (lead_dir @ z) * z)
    angle = np.arctan2(np.cross(a, f) @ z, a @ f)                # turn that squares the cloth to the machine
    goal = needle + z * set_down

    def moved(p, share, shift):
        R = Rot.from_rotvec(z * angle * share).as_matrix()
        return shift + R @ (p - spot)

    start = spot + z * CLEAR
    before = goal - f * 0.05 + z * 0.03
    out = {}
    for side, p in pinch.items():
        pts = [("lift", p + z * CLEAR)]
        pts += [(f"travel{k}", moved(p, k / 4, start + (before - start) * k / 4)) for k in (1, 2, 3, 4)]
        pts += [("in", moved(p, 1, goal + z * 0.005)), ("down", moved(p, 1, goal))]
        end = pts[-1][1]
        sideways = x if (end - needle) @ x > 0 else -x
        pts += [("out", end + sideways * 0.04), ("away", end + sideways * 0.04 + z * 0.06)]
        out[side] = pts
    return out


class Camera:
    def __init__(self):
        with open(CALIBS["left"]) as fh:
            c = json.load(fh)                    # intrinsics only
        self.fx, self.fy, self.cx, self.cy = c["fx"], c["fy"], c["cx"], c["cy"]

    def ray(self, u, v):
        return np.array([(u - self.cx) / self.fx, (v - self.cy) / self.fy, 1.0])

    def point(self, dep, u, v, r=4):
        w = dep[int(v) - r:int(v) + r + 1, int(u) - r:int(u) + r + 1]
        w = w[w > 0]
        if not w.size:
            raise RuntimeError(f"no depth at pixel {u:.0f},{v:.0f}")
        return self.ray(u, v) * float(np.median(w))

    def on_plane(self, u, v, centre, normal):
        d = self.ray(u, v)
        return d * (centre @ normal) / (d @ normal)

    def tag_face(self, dep, corners):
        """Tag centre and top-edge direction, from a plane fitted to the depth over the tag."""
        lo, hi = corners.min(0).astype(int), corners.max(0).astype(int)
        v, u = np.mgrid[lo[1]:hi[1] + 1, lo[0]:hi[0] + 1]
        d = dep[v, u]
        m = d > 0
        P = np.c_[(u[m] - self.cx) / self.fx * d[m], (v[m] - self.cy) / self.fy * d[m], d[m]]
        c = P.mean(0)
        n = np.linalg.svd(P - c)[2][2]
        tl, tr, br, bl = [self.on_plane(*p, c, n) for p in corners]
        return (tl + tr + br + bl) / 4, unit((tr - tl) + (br - bl))


def cloth_up(cam, dep, tags):
    P = np.array([cam.point(dep, *tags[k]) for k in (5, 6, 7, 8) if k in tags])
    if len(P) < 3:
        raise RuntimeError("need at least 3 cloth tags to know which way is up")
    c = P.mean(0)
    n = np.linalg.svd(P - c)[2][2]
    return c, -n if n @ c > 0 else n             # towards the camera side


def see(cam, img, dep):
    """Needle, machine frame, pinch points and leading edge, all in the camera frame."""
    import cloth_markers

    corners = cloth_markers.decode_tags(img, corners=True)
    if 9 not in corners:
        raise RuntimeError("tag 9 on the machine head is not visible")
    det = cloth_markers.detect(img, dep, cam.fx)
    tags = {k: v["px"] for k, v in det["tags"].items()}
    centre, tilted = cloth_up(cam, dep, tags)                    # the cloth's own plane, for the pinch points
    up = unit(UP_IN_CAMERA)
    t9, edge = cam.tag_face(dep, corners[9])
    M = machine_frame(t9, edge, up)
    needle = t9 + M @ NEEDLE_IN_TAG
    pinch = {s: cam.on_plane(*det["pinch"][s]["pinch_px"], centre, tilted) for s in ("left", "right")}
    far = np.mean([cam.point(dep, *tags[k]) for k in (5, 7) if k in tags], axis=0)
    near = np.mean([cam.point(dep, *tags[k]) for k in (6, 8) if k in tags], axis=0)
    across = unit(pinch["right"] - pinch["left"])
    lead_dir = far - near
    lead_dir = unit(lead_dir - (lead_dir @ up) * up - (lead_dir @ across) * across)
    mid = (pinch["left"] + pinch["right"]) / 2
    ys, xs = np.nonzero(det["mask"])
    along = [(cam.on_plane(u, v, centre, tilted) - mid) @ lead_dir for u, v in zip(xs[::25], ys[::25])]
    return needle, M, pinch, lead_dir, float(np.percentile(along, 99.5))


def reach(side, pts):
    """For each waypoint the flattest claw angle the arm can use there, or None."""
    from ik import ArmIK

    with open(CALIBS[side]) as fh:
        c = json.load(fh)
    R, t, dq = Rot.from_rotvec(c["R_cam_base_rotvec"]).as_matrix(), np.array(c["t_cam_base"]), np.array(c["dq_rad"])
    lim = np.array([100, 95, 95, 95 if side == "left" else 85, 150])
    ik, q, out = ArmIK(), np.zeros(5), []
    for name, p_cam in pts:
        p = R.T @ (p_cam - t)
        rad = unit(np.array([p[0], p[1], 0.0]))
        found = None
        for tilt in TILTS:
            a = np.radians(tilt)
            finger = rad * np.cos(a) + np.array([0, 0, -np.sin(a)])
            opening = unit(np.array([0, 0, 1.0]) - finger[2] * finger)
            r = ik.solve(p, q, finger=finger, opening=opening)
            if r.pos_err < 0.004 and r.axis_err < 0.12 and np.all(np.abs(np.degrees(r.q - dq)) <= lim):
                found, q = tilt, r.q
                break
        out.append((name, found, float(np.hypot(p[0], p[1])), float(p[2])))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image")
    ap.add_argument("--depth")
    a = ap.parse_args()
    import cv2

    if not a.image:
        host = os.environ.get("JETSON", "dwijen@dwijen")
        a.image, a.depth = "/tmp/place_color.png", "/tmp/place_depth.npy"
        for src, dst in (("color.png", a.image), ("depth.npy", a.depth)):
            subprocess.run(["scp", "-q", f"{host}:/tmp/sewing_latest_{src}", dst], check=True)
    cam = Camera()
    needle, M, pinch, lead_dir, lead = see(cam, cv2.imread(a.image), np.load(a.depth))
    paths = carry_targets(pinch, needle, M, lead_dir, lead)
    print(f"claws are {1000 * np.linalg.norm(pinch['right'] - pinch['left']):.0f} mm apart; leading edge "
          f"{1000 * lead:.0f} mm ahead of them; needle moves them "
          f"{1000 * np.linalg.norm(dict(paths['left'])['down'] - pinch['left']):.0f} mm")
    for side, pts in paths.items():
        print(f"{side} arm (calibration {os.path.basename(CALIBS[side])}):")
        for name, tilt, dist, height in reach(side, pts):
            print(f"  {name:8s} {100 * dist:5.1f} cm out, {100 * height:5.1f} cm high: "
                  + (f"reachable, claw {tilt} deg from level" if tilt is not None else "OUT OF REACH"))


if __name__ == "__main__":
    main()
