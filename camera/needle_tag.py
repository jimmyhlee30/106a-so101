"""Where the needle meets the needle plate, found from the marker on the sewing machine (tag 9). No arm moves.

    sim/.venv/bin/python camera/needle_tag.py set --needle 640,205     once: the needle point's pixel, by eye
    sim/.venv/bin/python camera/needle_tag.py find                     from then on, in the camera's newest picture

The plate and tag 9 are both fixed to the machine, so `set` stores the point in the tag's own frame and `find`
carries it back through wherever the tag is seen now: the camera or the machine may move. Set it again if the
tag is re-stuck. `set` draws needle_tag.png: look at it, the whole thing is only as good as the marked pixel.
`find` prints the point in the camera frame and in each arm's base frame, and draws needle_tag.png.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cloth_markers  # noqa: E402

TAG = 9
PATCH = 2.2     # the tilt is fitted over this many marker widths of the machine's flat face (1.5: twice the scatter)
FX = FY = 648.4
CX, CY = 640.0, 360.0
SAVED = os.path.join(HERE, "needle_tag.json")
DRAWING = os.path.join(HERE, "..", "needle_tag.png")


def ray(u, v):
    return np.array([(u - CX) / FX, (v - CY) / FY, 1.0])


def pixel(p):
    return np.array([FX * p[0] / p[2] + CX, FY * p[1] / p[2] + CY])


def plane(points):
    """(w) of the plane through camera-frame points, as w @ ray = 1 / depth. Fitting along the view keeps stray
    depth readings from turning the plane; the worst are left out, a few times over."""
    z = points[:, 2]
    rays = points / z[:, None]
    keep = np.abs(z - np.median(z)) < 0.025
    for _ in range(4):
        w = np.linalg.lstsq(rays[keep], 1.0 / z[keep], rcond=None)[0]
        off = np.abs(1.0 / (rays @ w) - z)
        keep = off <= max(np.percentile(off[keep], 75), 0.001)
    return w


def points_in(depth, quad):
    mask = np.zeros(depth.shape, np.uint8)
    cv2.fillConvexPoly(mask, quad.astype(np.int32), 1)
    v, u = np.nonzero((mask > 0) & (depth > 0))
    if len(u) < 50:
        raise RuntimeError("too little depth on the marker")
    z = depth[v, u]
    return np.stack([(u - CX) / FX * z, (v - CY) / FY * z, z], 1)


def tag_pose(corners, depth):
    """(R, t) of the marker in the camera frame: p_cam = R @ p_tag + t. `corners` is 4x2 pixels in the
    detector's order. The tilt comes from the depth over the marker and the flat face around it."""
    centre = corners.mean(0)
    w = plane(points_in(depth, centre + (corners - centre) * PATCH))
    p = np.array([ray(*uv) / (w @ ray(*uv)) for uv in corners])
    x = (p[1] - p[0]) + (p[2] - p[3])
    x /= np.linalg.norm(x)
    y = (p[3] - p[0]) + (p[2] - p[1])
    y -= x * (x @ y)
    y /= np.linalg.norm(y)
    return np.column_stack([x, y, np.cross(x, y)]), p.mean(0)


def point_at(depth, u, v, r_in=10, r_out=30):
    """The 3D point at a pixel, from a flat fit to the depth in a ring around it: the presser foot covers the
    point itself."""
    ys, xs = np.mgrid[max(0, int(v) - r_out):min(depth.shape[0], int(v) + r_out + 1),
                      max(0, int(u) - r_out):min(depth.shape[1], int(u) + r_out + 1)]
    rr = np.hypot(xs - u, ys - v)
    z = depth[ys, xs]
    sel = (rr >= r_in) & (rr <= r_out) & (z > 0)
    if sel.sum() < 40:
        raise RuntimeError("too little depth around the needle")
    A = np.c_[xs[sel] - u, ys[sel] - v, np.ones(sel.sum())]
    z = z[sel]
    keep = np.ones(len(z), bool)
    for _ in range(4):
        coef = np.linalg.lstsq(A[keep], z[keep], rcond=None)[0]
        off = np.abs(A @ coef - z)
        keep = off <= max(np.percentile(off[keep], 75), 0.002)
    return ray(u, v) * coef[2]


def corners_in(color):
    tags = cloth_markers.decode_tags(color, corners=True)
    if TAG not in tags:
        raise RuntimeError(f"tag {TAG} on the sewing machine is not visible")
    return tags[TAG]


def remember(corners, depth, needle_px):
    """The needle point in the tag's frame."""
    R, t = tag_pose(corners, depth)
    return R.T @ (point_at(depth, *needle_px) - t)


def locate(corners, depth, in_tag):
    """The needle point in the camera frame."""
    R, t = tag_pose(corners, depth)
    return R @ in_tag + t


def pictures(folder, count=5):
    """(colour picture, marker corners, depth): the corners and depth are middles over several new pictures."""
    import pick_two

    shots = []
    print(f"taking {count} pictures, about 15 s...", flush=True)
    for _ in range(count):
        shots.append(pick_two.latest_picture(folder))
        time.sleep(1.0)
    corners = np.median([corners_in(c) for c, _ in shots], axis=0)
    return shots[-1][0], corners, pick_two.steady_depth([d for _, d in shots])


def draw(color, p_cam, path):
    img = color.copy()
    u, v = np.round(pixel(p_cam)).astype(int)
    cv2.drawMarker(img, (int(u), int(v)), (0, 0, 255), cv2.MARKER_CROSS, 14, 1, cv2.LINE_AA)
    zoom = cv2.resize(img[max(v - 60, 0):v + 60, max(u - 90, 0):u + 90], None, fx=6, fy=6,
                      interpolation=cv2.INTER_CUBIC)
    cv2.imwrite(path, zoom)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["set", "find"])
    ap.add_argument("--needle", help="set: the needle point's pixel, u,v")
    a = ap.parse_args()
    try:
        color, corners, depth = pictures(os.path.join(os.environ.get("TMPDIR", "/tmp"), "needle_tag"))
        if a.what == "set":
            if not a.needle:
                raise SystemExit("set needs --needle u,v")
            px = [float(x) for x in a.needle.split(",")]
            in_tag = remember(corners, depth, px)
            with open(SAVED, "w") as f:
                json.dump({"tag": TAG, "needle_in_tag_m": in_tag.tolist(), "set_from_pixel": px,
                           "made": time.ctime()}, f, indent=1)
            print("saved", SAVED)
        elif not os.path.exists(SAVED):
            raise SystemExit("not set yet: needle_tag.py set --needle u,v")
        else:
            with open(SAVED) as f:
                in_tag = np.array(json.load(f)["needle_in_tag_m"])
        p = locate(corners, depth, in_tag)
    except RuntimeError as e:
        raise SystemExit(str(e))
    print(f"needle point: pixel ({pixel(p)[0]:.0f}, {pixel(p)[1]:.0f}), camera frame "
          f"{np.round(100 * p, 1).tolist()} cm")
    import pick_two

    for arm in pick_two.ARMS:
        path = pick_two.newest_calib(arm)
        if os.path.exists(path):
            with open(path) as f:
                C = json.load(f)
            R = cv2.Rodrigues(np.array(C["R_cam_base_rotvec"]))[0]
            print(f"  from the {arm} arm's base: {np.round(100 * R.T @ (p - np.array(C['t_cam_base'])), 1).tolist()} cm")
    draw(color, p, DRAWING)
    print("drawing:", os.path.abspath(DRAWING))


if __name__ == "__main__":
    main()
