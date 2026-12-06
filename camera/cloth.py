"""Find the white cloth, its left and right edges, and a pinch point on each edge.

Steps:
  1. white = low saturation + bright (HSV), only where depth is closer than `max_depth`
     (drops the wall and boxes behind), cleaned up, largest blob = the cloth.
  2. the sewing direction: from the cloth toward the needle (or image-up if unknown). Slice across
     it; in each slice the outermost cloth pixels are edge points. Points on the image border are dropped (cloth running out of view isn't an edge).
  3. a robust line through each side's points (outliers like a touching book trimmed) = edge.
  4. pinch point: on each edge at `along` (0 = near end, 1 = far end of the visible cloth),
     moved `inset_m` inward. Pixels per metre come from the depth there.

    .venv/bin/python cloth.py COLOR.png DEPTH.npy [--out cloth_test.png]
"""
import argparse

import cv2
import numpy as np

WHITE_S_MAX, WHITE_V_MIN = 60, 150
MIN_PLAIN_WHITE = 0.9       # share of the cloth area (tags excluded) that must be plain white


def cloth_mask(color, depth=None, max_depth=0.65, min_area_frac=0.03, tags=None, plain_min=MIN_PLAIN_WHITE):
    """The cloth = the biggest white blob that is *plain* white (>= MIN_PLAIN_WHITE of its area,
    tags on it excluded). Printed boxes, cards and paper have text/colour and fail that."""
    hsv = cv2.cvtColor(color, cv2.COLOR_BGR2HSV)
    white = (hsv[..., 1] <= WHITE_S_MAX) & (hsv[..., 2] >= WHITE_V_MIN)
    if depth is not None:
        # unknown depth is allowed (bright cloth can wash out), far is not
        white &= (depth == 0) | (depth < max_depth)
    m = white.astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    # cut off thin white strips touching the cloth (a book's page edge, cables) so they don't
    # make fake corners; rounds the real corners by only a few pixels
    k = max(5, int(round(31 * m.shape[1] / 1280)) | 1)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    tag_area = np.zeros_like(m)
    for _, cr in tags or []:
        cv2.fillConvexPoly(tag_area, np.asarray(cr).reshape(4, 2).astype(np.int32), 1)
    tag_area = cv2.dilate(tag_area, np.ones((25, 25), np.uint8)) > 0
    for k in np.argsort(-stats[1:, cv2.CC_STAT_AREA]) + 1:      # biggest first
        if stats[k, cv2.CC_STAT_AREA] < min_area_frac * m.size:
            break
        blob = (lab == k).astype(np.uint8)
        cnts, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        filled = np.zeros_like(blob)
        cv2.drawContours(filled, cnts, -1, 1, cv2.FILLED)
        inside = (filled > 0) & ~tag_area
        if inside.any() and white[inside].mean() >= plain_min:
            return filled.astype(bool)
    return None


def px_per_m(depth, uv, fx, win=7):
    if depth is None:
        return None
    u, v = int(round(uv[0])), int(round(uv[1]))
    h, w = depth.shape
    p = depth[max(0, v - win):min(h, v + win + 1), max(0, u - win):min(w, u + win + 1)]
    p = p[p > 0]
    return fx / float(np.median(p)) if len(p) >= 5 else None


def fit_line_trimmed(e, rounds=3):
    """Huber line fit, then drop points far from it and refit."""
    keep = np.ones(len(e), bool)
    for _ in range(rounds):
        vx, vy, x0, y0 = cv2.fitLine(e[keep].astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        d, p0 = np.array([vx, vy]), np.array([x0, y0])
        r = np.abs((e - p0) @ np.array([-d[1], d[0]]))
        keep = r <= max(2.5 * np.median(r[keep]), 3.0)
        if keep.sum() < 6:
            break
    return p0, d, keep, r


def find_edges(mask, toward=None, n_slices=60, border=4):
    """Left/right edge lines (point, direction) in pixels. `toward` = pixel the cloth is fed toward
    (the needle); edges are the sides parallel to that direction."""
    ys, xs = np.nonzero(mask)
    pts = np.c_[xs, ys].astype(np.float64)
    c = pts.mean(0)
    a = np.array([0.0, -1.0]) if toward is None else np.asarray(toward, float) - c
    a = a / np.linalg.norm(a)                       # along the sewing direction
    b = np.array([-a[1], a[0]])                     # across the cloth
    if b[0] < 0:                                    # b points to image-right
        b = -b
    s, t = (pts - c) @ a, (pts - c) @ b
    h, w = mask.shape
    on_border = (xs <= border) | (xs >= w - 1 - border) | (ys <= border) | (ys >= h - 1 - border)
    edges = {"left": [], "right": []}
    bins = np.linspace(s.min(), s.max(), n_slices + 1)
    idx = np.digitize(s, bins) - 1
    for i in range(n_slices):
        sel = np.nonzero(idx == i)[0]
        if len(sel) < 3:
            continue
        lo, hi = sel[np.argmin(t[sel])], sel[np.argmax(t[sel])]
        if not on_border[lo]:
            edges["left"].append(pts[lo])
        if not on_border[hi]:
            edges["right"].append(pts[hi])
    out = {"center": c, "axis": a, "across": b, "s_range": (s.min(), s.max())}
    for side in ("left", "right"):
        e = np.array(edges[side])
        if len(e) < 6:
            out[side] = None
            continue
        p0, d, keep, resid = fit_line_trimmed(e)
        if d @ a < 0:
            d = -d
        e = e[keep]
        se = (e - c) @ a
        out[side] = {"p0": p0, "dir": d, "points": e, "resid_px": float(np.median(resid[keep])),
                     "s_min": float(se.min()), "s_max": float(se.max())}
    return out


def pinch_points(edges, depth=None, fx=650.0, along=0.3, inset_m=0.02):
    """Point on each edge line at fraction `along` of its visible length, moved inward by inset_m."""
    res = {}
    c, a, b = edges["center"], edges["axis"], edges["across"]
    for side, inward in (("left", 1), ("right", -1)):
        e = edges.get(side)
        if e is None:
            res[side] = None
            continue
        s_target = e["s_min"] + along * (e["s_max"] - e["s_min"])
        # point on the edge line whose projection on the cloth axis is s_target
        k = (s_target - (e["p0"] - c) @ a) / (e["dir"] @ a)
        on_edge = e["p0"] + k * e["dir"]
        n = np.array([-e["dir"][1], e["dir"][0]])
        if n @ b * inward < 0:
            n = -n
        ppm = px_per_m(depth, on_edge, fx) or 1000.0
        res[side] = {"edge_px": on_edge, "pinch_px": on_edge + n * inset_m * ppm, "px_per_m": ppm}
    return res


def cloth_corners(mask, border=6, max_vertices=8):
    """Corners of the cloth outline: simplify the outline to a polygon, drop vertices on the image
    border (cloth running out of view) and shallow bends."""
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnt = max(cnts, key=cv2.contourArea)
    peri = cv2.arcLength(cnt, True)
    for eps in (0.01, 0.015, 0.02, 0.03, 0.04, 0.05):
        poly = cv2.approxPolyDP(cnt, eps * peri, True).reshape(-1, 2).astype(float)
        if len(poly) <= max_vertices:
            break
    h, w = mask.shape
    corners = []
    for i, p in enumerate(poly):
        if p[0] <= border or p[1] <= border or p[0] >= w - 1 - border or p[1] >= h - 1 - border:
            continue
        a, b = poly[i - 1] - p, poly[(i + 1) % len(poly)] - p
        ang = np.degrees(np.arccos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9), -1, 1)))
        if ang < 150:                                  # a real bend, not a nearly straight vertex
            corners.append({"px": p, "angle": ang})
    return corners, poly


def corner_pinch_points(mask, corners, depth, fx, tags, toward=None, inset_m=0.015):
    """One corner per side. With tags lying on the cloth: the corner nearest each tag, pinch moved
    from the corner toward the tag. Without tags: the two corners furthest toward `toward`
    (the needle / image top), pinch moved toward the cloth centre."""
    h, w = mask.shape
    on = []
    for tid, cr in tags or []:
        cr = np.asarray(cr, float).reshape(4, 2)
        u, v = np.clip(np.round(cr.mean(0)).astype(int), 0, [w - 1, h - 1])
        if mask[v, u]:
            on.append((int(tid), cr.mean(0)))
    res = {"left": None, "right": None}
    if not corners:
        return res
    pts = np.array([c["px"] for c in corners])
    centre = np.argwhere(mask)[:, ::-1].mean(0)
    picks = []
    if on:
        for tid, tc in on:
            k = int(np.argmin(np.linalg.norm(pts - tc, axis=1)))
            picks.append((pts[k], tc, tid))
    else:
        a = np.array([0.0, -1.0]) if toward is None else np.asarray(toward, float) - centre
        far = np.argsort(-(pts - centre) @ (a / np.linalg.norm(a)))[:2]
        picks = [(pts[k], centre, None) for k in far]
    picks.sort(key=lambda x: x[0][0])                   # left = smaller image x
    sides = ["left", "right"] if len(picks) > 1 else ["left" if picks[0][0][0] < centre[0] else "right"]
    for side, (cpx, target, tid) in zip(sides, picks[:2] if len(picks) > 1 else picks):
        d = target - cpx
        d = d / (np.linalg.norm(d) + 1e-9)
        ppm = px_per_m(depth, cpx + d * 10, fx) or 1000.0
        res[side] = {"corner_px": cpx, "pinch_px": cpx + d * inset_m * ppm, "tag_id": tid, "px_per_m": ppm}
    return res


def detect(color, depth=None, fx=650.0, max_depth=0.65, inset_m=0.015, toward=None, tags=None):
    """tags: [(id, corners)] detected AprilTags; tags on the cloth pick which cloth corners to pinch."""
    mask = cloth_mask(color, depth, max_depth, tags=tags)
    if mask is None:
        return None
    corners, poly = cloth_corners(mask)
    return {"mask": mask, "corners": corners, "poly": poly,
            "pinch": corner_pinch_points(mask, corners, depth, fx, tags, toward, inset_m)}


def draw(img, det):
    if det is None:
        cv2.putText(img, "no cloth", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        return img
    cnts, _ = cv2.findContours(det["mask"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(img, cnts, -1, (255, 255, 0), 1, cv2.LINE_AA)
    for c in det["corners"]:
        cv2.circle(img, tuple(np.round(c["px"]).astype(int)), 6, (255, 255, 0), -1, cv2.LINE_AA)
    for side in ("left", "right"):
        p = det["pinch"].get(side)
        if p is None:
            continue
        cpx, q = tuple(np.round(p["corner_px"]).astype(int)), tuple(np.round(p["pinch_px"]).astype(int))
        cv2.circle(img, cpx, 9, (0, 255, 0), 2, cv2.LINE_AA)           # the cloth corner
        cv2.circle(img, q, 12, (0, 0, 255), 3, cv2.LINE_AA)            # where to pinch
        cv2.circle(img, q, 3, (0, 0, 255), -1, cv2.LINE_AA)
        label = f"pinch {side[0].upper()}"
        if p.get("p_cam") is not None:
            label += f" {100 * p['p_cam'][2]:.0f}cm"
        cv2.putText(img, label, (q[0] + 14, q[1] + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("color")
    ap.add_argument("depth", nargs="?")
    ap.add_argument("--fx", type=float, default=648.4)
    ap.add_argument("--out", default="cloth_test.png")
    ap.add_argument("--toward", help="u,v pixel the cloth feeds toward (needle)")
    a = ap.parse_args()
    img = cv2.imread(a.color)
    depth = np.load(a.depth).astype(np.float32) if a.depth else None
    tw = [float(x) for x in a.toward.split(",")] if a.toward else None
    c, ids, _ = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_25h9)).detectMarkers(
        cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    tags = [] if ids is None else list(zip(ids.ravel(), c))
    det = detect(img, depth, a.fx, toward=tw, tags=tags)
    if det:
        print("corners:", [np.round(c["px"]).astype(int).tolist() for c in det["corners"]])
        for side in ("left", "right"):
            p = det["pinch"][side]
            print(side, None if p is None else f"corner {np.round(p['corner_px']).astype(int).tolist()} "
                  f"-> pinch {np.round(p['pinch_px']).astype(int).tolist()} (tag {p['tag_id']})")
    cv2.imwrite(a.out, draw(img.copy(), det))


if __name__ == "__main__":
    main()
