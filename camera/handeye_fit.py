"""Fit the D405 -> left-arm-base transform from calib_hand.py data. Computes only: moves nothing.

    sim/.venv/bin/python camera/handeye_fit.py /tmp/handeye_hand [--out camera/arm_left_calib_new.json]

Model:  p_cam = R @ (T_link(urdf_q) @ tag_off) + t,   urdf_q = radians(lerobot_deg) + dq
Table constraint: the cloth tags (5-8) lie on a level table, so in the base frame they share one height
z0 (about 0: the arm base stands on the table). Without it a camera tilt and a shoulder zero error look
alike when the base only turns through a narrow range, and the table comes out tilted.
Unknowns: R, t (camera pose), tag_off (where tag 4 sits on its link), dq for shoulder_lift and elbow_flex.
The link the tag is stuck to is not assumed: each is tried and the best fit kept. Reports the error on the
fitted poses and, more honestly, on poses left out of the fit (leave-one-out). Writes a NEW file; the
existing arm_left_calib.json is not touched.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "sim")]
_cmeel = os.path.join(HERE, "..", "sim", ".venv", "lib", f"python{sys.version_info[0]}.{sys.version_info[1]}",
                      "site-packages", "cmeel.prefix", "lib", f"python{sys.version_info[0]}.{sys.version_info[1]}",
                      "site-packages")
sys.path.append(_cmeel)          # Python 3.13 skips the .pth that adds this if macOS marks the venv hidden
import cloth_markers  # noqa: E402
from ik import ArmIK  # noqa: E402

J = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
LINKS = ["upper_arm_link", "lower_arm_link", "wrist_link", "gripper_link"]
OLD = json.load(open(os.path.join(HERE, "arm_left_calib.json")))
FX, FY, CX, CY = OLD["fx"], OLD["fy"], OLD["cx"], OLD["cy"]
ik = ArmIK()


def observe(folder, pose):
    """Tag-4 centre in the camera frame (m): centre pixel + median depth over the tag's face."""
    img = cv2.imread(f"{folder}/c{pose['i']:02d}.png")
    dep = np.load(f"{folder}/d{pose['i']:02d}.npy")
    corners = cloth_markers.decode_tags(img, corners=True)[4]
    centre = corners.mean(0)
    mask = np.zeros(dep.shape, np.uint8)
    cv2.fillConvexPoly(mask, (centre + 0.7 * (corners - centre)).astype(np.int32), 1)
    z = dep[(mask == 1) & (dep > 0)]
    z = float(np.median(z))
    return np.array([(centre[0] - CX) / FX * z, (centre[1] - CY) / FY * z, z])


def link_poses(q_deg, link, dq2):
    q = np.radians(q_deg) + np.array([0, dq2[0], dq2[1], 0, 0])
    for name, val in zip(J, q):
        ik.robot.set_joint(name, float(val))
    ik.robot.update_kinematics()
    return ik.robot.get_T_world_frame(link)


TABLE_Z, TABLE_Z_SIGMA = 0.003, 0.004      # prior on the cloth height in the base frame (m)


def cloth_points(folder, poses):
    """Cloth tags 5-8 in the camera frame, median over every calibration frame that shows them."""
    seen = {}
    for pose in poses:
        img = cv2.imread(f"{folder}/c{pose['i']:02d}.png")
        dep = np.load(f"{folder}/d{pose['i']:02d}.npy")
        for k, (u, v) in cloth_markers.decode_tags(img).items():
            if k not in (5, 6, 7, 8):
                continue
            w = dep[int(v) - 4:int(v) + 5, int(u) - 4:int(u) + 5]
            w = w[w > 0]
            if w.size:
                z = float(np.median(w))
                seen.setdefault(k, []).append([(u - CX) / FX * z, (v - CY) / FY * z, z])
    return np.array([np.median(np.array(seen[k]), axis=0) for k in sorted(seen)])


def cloth_height(x, C):
    """Base-frame z of the cloth tags under calibration x."""
    return ((C - x[3:6]) @ Rot.from_rotvec(x[:3]).as_matrix())[:, 2]


def full_residuals(x, Q, P, link, C):
    """Arm-tag errors, plus (with cloth points) level-table errors; x[11] is the table height z0."""
    out = [residuals(x[:11], Q, P, link).ravel()]
    if len(C):
        out.append(2.0 * (cloth_height(x, C) - x[11]))
        out.append([0.006 * (x[11] - TABLE_Z) / TABLE_Z_SIGMA])
    return np.concatenate(out)


def residuals(x, Q, P, link):
    R, t, off, dq2 = Rot.from_rotvec(x[:3]).as_matrix(), x[3:6], x[6:9], x[9:11]
    out = []
    for q, p in zip(Q, P):
        T = link_poses(q, link, dq2)
        out.append(R @ (T[:3, :3] @ off + T[:3, 3]) + t - p)
    return np.array(out)


def initial_guess(Q, P, link, off, dq2):
    """Rigid fit (Kabsch) of camera points onto model points for a given tag offset and joint offsets."""
    B = np.array([(lambda T: T[:3, :3] @ off + T[:3, 3])(link_poses(q, link, dq2)) for q in Q])
    bc, pc = B.mean(0), P.mean(0)
    U, _, Vt = np.linalg.svd((B - bc).T @ (P - pc))
    R = Vt.T @ np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
    return np.concatenate([Rot.from_matrix(R).as_rotvec(), pc - R @ bc, off, dq2])


def fit(Q, P, link, C, starts=12, x0=None):
    rng = np.random.default_rng(0)
    guesses = [x0] if x0 is not None else [
        np.r_[initial_guess(Q, P, link, np.zeros(3) if k == 0 else rng.uniform(-0.05, 0.05, 3),
                            np.array(OLD["dq_rad"][1:3])), TABLE_Z] for k in range(starts)]
    best = None
    for g in guesses:
        r = least_squares(lambda x: full_residuals(x, Q, P, link, C), g, loss="soft_l1", f_scale=0.006,
                          x_scale=[1, 1, 1, .1, .1, .1, .03, .03, .03, .3, .3, .01], max_nfev=300)
        if best is None or r.cost < best.cost:
            best = r
    return best


def errors_mm(x, Q, P, link):
    return 1000 * np.linalg.norm(residuals(x[:11], Q, P, link), axis=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--out", default=os.path.join(HERE, "arm_left_calib_new.json"))
    a = ap.parse_args()
    poses = json.load(open(f"{a.folder}/poses.json"))["poses"]
    Q = np.array([p["q_deg"] for p in poses])
    P = np.array([observe(a.folder, p) for p in poses])
    C = cloth_points(a.folder, poses)
    print(f"table constraint from {len(C)} cloth tags" if len(C) >= 3 else "WARNING: under 3 cloth tags: no table constraint")
    C = C if len(C) >= 3 else np.empty((0, 3))
    print(f"{len(Q)} poses; tag distance from camera {P[:, 2].min():.2f}..{P[:, 2].max():.2f} m")

    results = {}
    for link in LINKS:
        r = fit(Q, P, link, C)
        e = errors_mm(r.x, Q, P, link)
        results[link] = (r, e)
        print(f"  tag on {link:15s} rms {np.sqrt((e ** 2).mean()):6.1f} mm   median {np.median(e):5.1f}   max {e.max():5.1f}")
    link = min(results, key=lambda k: results[k][0].cost)
    r, e = results[link]
    x = r.x

    loo = []
    for i in range(len(Q)):
        keep = np.arange(len(Q)) != i
        xi = fit(Q[keep], P[keep], link, C, x0=x).x
        loo.append(errors_mm(xi, Q[i:i + 1], P[i:i + 1], link)[0])
    loo = np.array(loo)

    t, off, dq = x[3:6], x[6:9], np.degrees(x[9:11])
    if len(C):
        print(f"\ncloth tags height in the base frame (mm): {np.round(1000 * cloth_height(x, C)).astype(int).tolist()}")
    print(f"\nbest: tag on {link}")
    print(f"  fitted poses : rms {np.sqrt((e ** 2).mean()):.1f} mm, median {np.median(e):.1f}, max {e.max():.1f}")
    print(f"  left-out pose: rms {np.sqrt((loo ** 2).mean()):.1f} mm, median {np.median(loo):.1f}, max {loo.max():.1f}")
    print(f"  tag offset on link (mm) {np.round(1000 * off).astype(int).tolist()}")
    print(f"  joint offsets: shoulder_lift {dq[0]:+.1f} deg (old {np.degrees(OLD['dq_rad'][1]):+.1f}), "
          f"elbow_flex {dq[1]:+.1f} deg (old {np.degrees(OLD['dq_rad'][2]):+.1f})")
    print(f"  camera position in the base frame (m) {np.round(-Rot.from_rotvec(x[:3]).as_matrix().T @ t, 3).tolist()}"
          f"  (old {np.round(-Rot.from_rotvec(OLD['R_cam_base_rotvec']).as_matrix().T @ np.array(OLD['t_cam_base']), 3).tolist()})")
    print("  per pose (i: error mm, distance m):",
          "  ".join(f"{p['i']}:{err:.0f}@{z:.2f}" for p, err, z in zip(poses, e, P[:, 2])))

    json.dump({"note": f"left arm hand-eye (hand-guided, {len(Q)} poses): p_cam = R @ p_base + t; urdf_q = lerobot_rad + dq; "
                       f"tag 4 on {link} at tag_off_m",
               "R_cam_base_rotvec": x[:3].tolist(), "t_cam_base": t.tolist(), "tag_off_m": off.tolist(),
               "dq_rad": [0, float(x[9]), float(x[10]), 0, 0], "tag_link": link,
               "fx": FX, "fy": FY, "cx": CX, "cy": CY,
               "rms_mm": float(np.sqrt((e ** 2).mean())), "left_out_rms_mm": float(np.sqrt((loo ** 2).mean()))},
              open(a.out, "w"), indent=1)
    print("saved", a.out)


if __name__ == "__main__":
    main()
