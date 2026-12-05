"""Find where the camera is relative to the table, using the printed ChArUco board lying flat on it.

    sudo camera/.venv/bin/python camera/calibrate.py [--square-mm 35] [--frames 30]

Writes camera/camera_table.json and camera/calib_check.png (detected corners, table axes and a grid
with the board's square size drawn on the table plane: if it lines up with the squares, it worked).
Runs at 1280x720 so the markers are big enough to read; the pose doesn't depend on resolution.

Table frame (metres): origin at the board's top-left outer corner (as printed, text at the bottom),
x along the board's top edge to the right, y toward the board's top edge (away from the text),
z up out of the table. Later we can re-anchor it to the machine needle or the arm bases.
"""
import argparse
import datetime
import json
import os

import cv2
import numpy as np

from board import SQUARE_MM, SQUARES_X, SQUARES_Y, make_board

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_JSON = os.path.join(HERE, "camera_table.json")
OUT_IMG = os.path.join(HERE, "calib_check.png")
MIN_CORNERS = 8

# OpenCV board frame: x right, y down the page, z into the table.  Table frame: flip y and z.
R_BOARD_TABLE = np.diag([1.0, -1.0, -1.0])     # table coords -> board coords (its own inverse)


def detect(img, board):
    """Return {corner_id: (u, v)} for the ChArUco corners found in one image."""
    det = cv2.aruco.CharucoDetector(board)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    corners, ids, _, _ = det.detectBoard(gray)
    if ids is None:
        return {}
    return {int(i): c.ravel() for i, c in zip(ids.ravel(), corners)}


def average_detections(dets):
    """Average each corner's pixel position over frames (camera and board are static)."""
    acc = {}
    for d in dets:
        for i, uv in d.items():
            acc.setdefault(i, []).append(uv)
    ids = sorted(i for i, v in acc.items() if len(v) >= max(1, len(dets) // 2))
    return np.array(ids), np.array([np.mean(acc[i], axis=0) for i in ids])


def solve_pose(obj, rays):
    """Board pose from 3D board points and unit-depth camera rays (lens model already removed).

    Returns R, t with  p_cam = R @ p_board + t."""
    K, dist = np.eye(3), np.zeros(5)
    norm = rays[:, :2].astype(np.float64)
    ok, rvec, tvec = cv2.solvePnP(obj, norm, K, dist, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        raise RuntimeError("solvePnP failed")
    rvec, tvec = cv2.solvePnPRefineLM(obj, norm, K, dist, rvec, tvec)
    return cv2.Rodrigues(rvec)[0], tvec.ravel()


def board_to_table(R_cb, t_cb):
    """Camera<-board pose -> camera<-table pose and the 4x4 transforms both ways."""
    R_ct = R_cb @ R_BOARD_TABLE
    T_cam_table = np.eye(4)
    T_cam_table[:3, :3], T_cam_table[:3, 3] = R_ct, t_cb
    return T_cam_table, np.linalg.inv(T_cam_table)


def pixels_to_table(rays, T_cam_table):
    """Intersect camera rays (N,3) with the table plane z=0. Returns table-frame points (N,3)."""
    R, t = T_cam_table[:3, :3], T_cam_table[:3, 3]
    n = R[:, 2]                         # table z axis in camera frame
    s = (n @ t) / (rays @ n)            # ray scale to hit the plane
    p_cam = rays * s[:, None]
    return (p_cam - t) @ R              # = R.T @ (p - t) per row


def load(path=OUT_JSON):
    with open(path) as f:
        c = json.load(f)
    c["T_cam_table"] = np.array(c["T_cam_table"])
    c["T_table_cam"] = np.array(c["T_table_cam"])
    return c


def draw_check(img, project, T_cam_table, px, reproj, square_mm=SQUARE_MM):
    """Detected corners (green), reprojected corners (red), table axes, square-size grid on the table."""
    out = img.copy()
    R, t = T_cam_table[:3, :3], T_cam_table[:3, 3]
    to_px = lambda P: project(np.asarray(P) @ R.T + t)

    sq = square_mm / 1000
    w, h = SQUARES_X * sq, SQUARES_Y * sq
    m = 6 * sq                                             # grid reaches this far past the board
    for x in np.arange(-m, w + m + 1e-9, sq):              # grid lines in table frame
        a, b = to_px([[x, m, 0], [x, -h - m, 0]])
        cv2.line(out, tuple(map(int, a)), tuple(map(int, b)), (255, 200, 0), 1, cv2.LINE_AA)
    for y in np.arange(m, -h - m - 1e-9, -sq):
        a, b = to_px([[-m, y, 0], [w + m, y, 0]])
        cv2.line(out, tuple(map(int, a)), tuple(map(int, b)), (255, 200, 0), 1, cv2.LINE_AA)

    for uv in px:
        cv2.circle(out, tuple(map(int, uv)), 4, (0, 255, 0), -1)
    for uv in reproj:
        cv2.circle(out, tuple(map(int, uv)), 2, (0, 0, 255), -1)

    o, ax, ay, az = to_px([[0, 0, 0], [0.05, 0, 0], [0, 0.05, 0], [0, 0, 0.05]])
    for end, col, name in ((ax, (0, 0, 255), "x"), (ay, (0, 255, 0), "y"), (az, (255, 0, 0), "z")):
        cv2.arrowedLine(out, tuple(map(int, o)), tuple(map(int, end)), col, 3, cv2.LINE_AA, tipLength=0.2)
        cv2.putText(out, name, tuple(map(int, end)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--square-mm", type=float, default=SQUARE_MM, help="measured square size of your print")
    ap.add_argument("--frames", type=int, default=30)
    ap.add_argument("--save-raw", help="also save the raw colour image here")
    args = ap.parse_args()

    from rs_camera import Camera          # imported here so the maths above can be used without a camera
    board = make_board(args.square_mm)
    all_obj = board.getChessboardCorners()

    with Camera(1280, 720, 5) as cam:
        dets, img, depth = [], None, None
        for _ in range(args.frames):
            img, depth = cam.grab()
            d = detect(img, board)
            if len(d) >= MIN_CORNERS:
                dets.append(d)
        print(f"board seen in {len(dets)}/{args.frames} frames")
        if args.save_raw:
            cv2.imwrite(args.save_raw, img)
        if not dets:
            cv2.imwrite(OUT_IMG, img)
            raise SystemExit(f"board not found. Check {OUT_IMG}: is the whole board in view, flat, and lit?")

        ids, px = average_detections(dets)
        obj = all_obj[ids].astype(np.float64)
        rays = cam.pixels_to_rays(px)
        R_cb, t_cb = solve_pose(obj, rays)
        T_cam_table, T_table_cam = board_to_table(R_cb, t_cb)

        reproj = cam.ray_to_pixel(obj @ R_cb.T + t_cb)
        err = np.linalg.norm(reproj - px, axis=1)

        # Independent check with the depth camera: measured vs predicted distance at each corner.
        pred_z = (obj @ R_cb.T + t_cb)[:, 2]
        meas = np.array([np.median(depth[max(0, int(v) - 2):int(v) + 3, max(0, int(u) - 2):int(u) + 3])
                         for u, v in px])
        ok = meas > 0
        depth_diff_mm = 1000 * (meas[ok] - pred_z[ok]) if ok.any() else np.array([])

        cam_pos = T_table_cam[:3, 3]
        view_dir = T_table_cam[:3, 2]                 # camera optical axis in table frame
        tilt = np.degrees(np.arccos(np.clip(-view_dir[2], -1, 1)))

        print(f"corners used: {len(ids)} of {len(all_obj)}")
        print(f"reprojection error: mean {err.mean():.2f} px, max {err.max():.2f} px")
        print(f"camera above table: {100 * cam_pos[2]:.1f} cm, tilted {tilt:.0f} deg from straight down")
        print(f"camera position in table frame (cm): {np.round(100 * cam_pos, 1)}")
        if len(depth_diff_mm):
            print(f"depth camera vs calibration at {ok.sum()} corners: median {np.median(depth_diff_mm):+.1f} mm, "
                  f"spread (IQR) {np.subtract(*np.percentile(depth_diff_mm, [75, 25])):.1f} mm")

        cv2.imwrite(OUT_IMG, draw_check(img, cam.ray_to_pixel, T_cam_table, px, reproj, args.square_mm))
        intr = cam.intr
        result = {
            "created": datetime.datetime.now().isoformat(timespec="seconds"),
            "camera_serial": cam.serial,
            "image_size": [intr.width, intr.height],
            "intrinsics": {"fx": intr.fx, "fy": intr.fy, "ppx": intr.ppx, "ppy": intr.ppy,
                           "model": str(intr.model), "coeffs": list(intr.coeffs)},
            "board": {"squares": [SQUARES_X, SQUARES_Y], "square_mm": args.square_mm},
            "frame_note": "table frame: origin at board top-left outer corner, x right along top edge, "
                          "y toward top edge, z up. T_cam_table maps table points into the camera frame.",
            "T_cam_table": T_cam_table.round(6).tolist(),
            "T_table_cam": T_table_cam.round(6).tolist(),
            "camera_height_m": round(float(cam_pos[2]), 4),
            "reprojection_error_px": {"mean": round(float(err.mean()), 3), "max": round(float(err.max()), 3)},
        }
        with open(OUT_JSON, "w") as f:
            json.dump(result, f, indent=2)
        print("wrote", OUT_JSON, "and", OUT_IMG)


if __name__ == "__main__":
    main()
