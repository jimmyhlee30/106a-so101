"""The 4 AprilTags on the cloth, tracked even when their IDs can't be read.

Each tag is a black square on white cloth, so even when the decoder fails it shows up as a dark
blob inside the cloth mask. We save the 4 tags' pixel layout once (all 4 decoded) and then, every
frame, find the dark blobs + any decoded tags, and fit the saved layout to them with a 2D similarity
(shift, rotation, scale): decoded IDs pin the labels, the fit labels the rest. A tag that's hidden
(e.g. under the gripper) is filled in from the fit and flagged "predicted".

Pinch points: the left one is on the cloth's left edge beside tag 5, the right one on the right
edge beside tag 7, `inset_m` inside the edge. "Outward" = from the tag away from its partner.

    .venv/bin/python cloth_markers.py save COLOR.png            # store layout (all 4 tags visible)
    .venv/bin/python cloth_markers.py test COLOR.png DEPTH.npy  # -> markers_test.png
"""
import itertools
import json
import os
import sys

import cv2
import numpy as np

import cloth

HERE = os.path.dirname(os.path.abspath(__file__))
LAYOUT_PATH = os.path.join(HERE, "cloth_markers.json")
SLOTS = [5, 7, 6, 8]                      # top-left, top-right (by the machine), bottom-left, bottom-right
PINCH = {"left": (5, 7), "right": (7, 5)}  # pinch beside tag, outward = away from partner tag
DICT = cv2.aruco.DICT_APRILTAG_25h9


def decode_tags(color, corners=False):
    """{id: centre} (or {id: 4x2 corners} with corners=True)."""
    c, ids, _ = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(DICT)).detectMarkers(
        cv2.cvtColor(color, cv2.COLOR_BGR2GRAY))
    if ids is None:
        return {}
    return {int(i): (cc.reshape(4, 2) if corners else cc.reshape(4, 2).mean(0)) for i, cc in zip(ids.ravel(), c)}


def dark_blobs(color, mask, min_px=60, max_px=6000):
    """Centres of tag-like dark blobs inside the cloth."""
    hsv = cv2.cvtColor(color, cv2.COLOR_BGR2HSV)
    inner = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    dark = ((hsv[..., 2] < 100) & inner).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))   # tag pattern -> one blob
    n, lab, st, cen = cv2.connectedComponentsWithStats(dark, connectivity=8)
    out = []
    for k in range(1, n):
        a, w, h = st[k, cv2.CC_STAT_AREA], st[k, cv2.CC_STAT_WIDTH], st[k, cv2.CC_STAT_HEIGHT]
        if min_px <= a <= max_px and 0.4 < w / h < 2.5 and a / (w * h) > 0.22:
            out.append(cen[k])
    return out


def _sim(src, dst):
    """2D similarity src->dst from 2+ point pairs: returns (scale*R, t)."""
    s, d = np.asarray(src, float), np.asarray(dst, float)
    ms, md = s.mean(0), d.mean(0)
    a, b = s - ms, d - md
    zs, zd = a[:, 0] + 1j * a[:, 1], b[:, 0] + 1j * b[:, 1]
    c = (np.conj(zs) @ zd) / (np.conj(zs) @ zs)
    M = np.array([[c.real, -c.imag], [c.imag, c.real]])
    return M, md - M @ ms


def locate(color, mask, layout, max_rot_deg=60):
    """{tag_id: {"px": (u, v), "how": "decoded" | "blob" | "predicted"}} or None."""
    ref = np.array([layout[str(t)] for t in SLOTS])
    dec = decode_tags(color)
    cands = [(np.asarray(p), t) for t, p in dec.items() if t in SLOTS]
    for b in dark_blobs(color, mask):                      # blobs not already a decoded tag
        if all(np.linalg.norm(b - p) > 15 for p, _ in cands):
            cands.append((np.asarray(b), None))
    if len(cands) < 2:
        return None
    radius = 0.35 * min(np.linalg.norm(ref[i] - ref[j]) for i, j in itertools.combinations(range(4), 2))
    best = None
    for (i, ci), (j, cj) in itertools.permutations(enumerate(cands), 2):
        for si, sj in itertools.permutations(range(4), 2):
            if (ci[1] not in (None, SLOTS[si])) or (cj[1] not in (None, SLOTS[sj])):
                continue
            M, t = _sim([ref[si], ref[sj]], [ci[0], cj[0]])
            scale, rot = np.sqrt(abs(np.linalg.det(M))), np.degrees(np.arctan2(M[1, 0], M[0, 0]))
            if abs(rot) > max_rot_deg or not 0.6 < scale < 1.6:
                continue
            pred = ref @ M.T + t
            used, match, err, ok = set(), {}, 0.0, True
            for s in range(4):
                dists = [(np.linalg.norm(c[0] - pred[s]), k) for k, c in enumerate(cands) if k not in used]
                if not dists:
                    continue
                dmin, k = min(dists)
                if dmin < radius:
                    if cands[k][1] not in (None, SLOTS[s]):
                        ok = False
                        break
                    used.add(k); match[s] = k; err += dmin
            if not ok:
                continue
            n_id = sum(cands[k][1] == SLOTS[s] for s, k in match.items())
            score = (n_id, len(match), -err)
            if best is None or score > best[0]:
                best = (score, match)
    if best is None:
        return None
    match = best[1]
    M, t = _sim([ref[s] for s in match], [cands[k][0] for k in match.values()])
    pred = ref @ M.T + t
    out = {}
    for s, tid in enumerate(SLOTS):
        if s in match:
            k = match[s]
            out[tid] = {"px": cands[k][0], "how": "decoded" if cands[k][1] == tid else "blob"}
        else:
            out[tid] = {"px": pred[s], "how": "predicted"}
    return out


def pinch_points(mask, tags, depth=None, fx=648.4, inset_m=0.015):
    res = {}
    h, w = mask.shape
    for side, (tid, partner) in PINCH.items():
        p, q = np.asarray(tags[tid]["px"], float), np.asarray(tags[partner]["px"], float)
        d = (p - q) / np.linalg.norm(p - q)                  # outward, across the cloth
        edge = p.copy()
        for step in range(1, 400):                           # walk out until we leave the cloth
            x = p + d * step
            u, v = int(round(x[0])), int(round(x[1]))
            if not (0 <= u < w and 0 <= v < h) or not mask[v, u]:
                break
            edge = x
        ppm = cloth.px_per_m(depth, p, fx) or 1000.0
        res[side] = {"tag": tid, "edge_px": edge, "pinch_px": edge - d * inset_m * ppm,
                     "how": tags[tid]["how"]}
    return res


def detect(color, depth=None, fx=648.4, inset_m=0.015, max_depth=0.65):
    if not os.path.exists(LAYOUT_PATH):
        return None
    layout = json.load(open(LAYOUT_PATH))
    tags = list(decode_tags(color, corners=True).items())
    mask = cloth.cloth_mask(color, depth, max_depth, tags=tags, plain_min=0.85)
    if mask is None:
        return None
    m = locate(color, mask, layout)
    if m is None:
        return {"mask": mask, "tags": None, "pinch": {}}
    return {"mask": mask, "tags": m, "pinch": pinch_points(mask, m, depth, fx, inset_m)}


def draw(img, det):
    if det is None:
        return img
    cnts, _ = cv2.findContours(det["mask"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(img, cnts, -1, (255, 255, 0), 1, cv2.LINE_AA)
    col = {"decoded": (0, 255, 0), "blob": (0, 200, 255), "predicted": (255, 0, 255)}
    for tid, t in (det["tags"] or {}).items():
        u, v = np.int32(np.round(t["px"]))
        cv2.circle(img, (u, v), 14, col[t["how"]], 2, cv2.LINE_AA)
        cv2.putText(img, f"{tid} {t['how'][0]}", (u + 16, v - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col[t["how"]], 1)
    for side, p in det["pinch"].items():
        q = tuple(np.int32(np.round(p["pinch_px"])))
        cv2.circle(img, q, 12, (0, 0, 255), 3, cv2.LINE_AA)
        cv2.circle(img, q, 3, (0, 0, 255), -1)
        cv2.putText(img, f"pinch {side[0].upper()}", (q[0] - 30, q[1] - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    return img


if __name__ == "__main__":
    cmd, path = sys.argv[1], sys.argv[2]
    img = cv2.imread(path)
    if cmd == "save":
        d = decode_tags(img)
        missing = [t for t in SLOTS if t not in d]
        if missing:
            sys.exit(f"tags {missing} not decoded: need all 4 to save the layout")
        json.dump({str(t): d[t].tolist() for t in SLOTS}, open(LAYOUT_PATH, "w"), indent=1)
        print("saved", LAYOUT_PATH)
    else:
        dep = np.load(sys.argv[3]).astype(np.float32) if len(sys.argv) > 3 else None
        det = detect(img, dep)
        for tid, t in (det["tags"] or {}).items():
            print(tid, t["how"], np.round(t["px"]).tolist())
        for s, p in det["pinch"].items():
            print("pinch", s, np.round(p["pinch_px"]).tolist(), "(tag", p["tag"], p["how"] + ")")
        out = sys.argv[4] if len(sys.argv) > 4 else "markers_test.png"
        cv2.imwrite(out, draw(img.copy(), det))
