"""Find the sewing needle point (where the needle meets the needle plate) in every camera frame.

How: a reference picture of the needle plate, with the needle point marked once, is matched to
each new frame by its features (SIFT + RANSAC homography). That maps the marked point into the new
frame even if the camera moved a bit. The 3D point comes from a plane fitted to the plate's depth,
intersected with that pixel's ray.

Set the reference (once, or after the machine/camera moves a lot):
    .venv/bin/python needle.py set COLOR.png --needle 590,216 --box 535,182,665,252
Test on a saved frame:
    .venv/bin/python needle.py test COLOR.png [DEPTH.npy]
"""
import argparse
import json
import os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REF_DIR = os.path.join(HERE, "needle_ref")
MIN_INLIERS = 12


class NeedleTracker:
    def __init__(self, ref_dir=REF_DIR):
        with open(os.path.join(ref_dir, "ref.json")) as f:
            meta = json.load(f)
        ref = cv2.imread(os.path.join(ref_dir, "ref.png"), cv2.IMREAD_GRAYSCALE)
        self.needle_ref = np.array(meta["needle_px"], float)
        x0, y0, x1, y1 = self.box_ref = meta["plate_box"]
        mask = np.zeros_like(ref)
        mask[y0:y1, x0:x1] = 255
        self.sift = cv2.SIFT_create()
        self.kp_ref, self.des_ref = self.sift.detectAndCompute(ref, mask)
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        self.ref_shape = ref.shape
        self.last = None                    # last good result (used while the plate is covered)

    def locate(self, color, depth=None, pixel_to_ray=None):
        """Return dict(px, inliers, H, ok, [p_cam]) or the last good result marked stale."""
        gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY) if color.ndim == 3 else color
        if gray.shape != self.ref_shape:
            raise ValueError(f"frame is {gray.shape[::-1]}, reference is {self.ref_shape[::-1]}: use the same resolution")
        kp, des = self.sift.detectAndCompute(gray, None)
        res = None
        if des is not None and len(kp) >= MIN_INLIERS:
            good = [m for m, n in (p for p in self.matcher.knnMatch(self.des_ref, des, k=2) if len(p) == 2)
                    if m.distance < 0.75 * n.distance]
            if len(good) >= MIN_INLIERS:
                src = np.float32([self.kp_ref[m.queryIdx].pt for m in good])
                dst = np.float32([kp[m.trainIdx].pt for m in good])
                H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
                n_in = int(inl.sum()) if inl is not None else 0
                if H is not None and n_in >= MIN_INLIERS:
                    px = cv2.perspectiveTransform(self.needle_ref.reshape(1, 1, 2), H).ravel()
                    res = {"px": px, "inliers": n_in, "matches": len(good), "H": H, "ok": True}
        if res is None:
            if self.last is None:
                return {"ok": False, "stale": False}
            return {**self.last, "ok": False, "stale": True}

        if depth is not None and pixel_to_ray is not None:
            res["p_cam"] = self._point_3d(res, depth, pixel_to_ray)
        self.last = res
        return res

    def plate_outline(self, H):
        x0, y0, x1, y1 = self.box_ref
        c = np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(c, H).reshape(-1, 2)

    def _point_3d(self, res, depth, pixel_to_ray, r_in=10, r_out=30):
        """Depth of the plate at the needle pixel, from a ring of pixels around it.

        The presser foot covers the point itself, and the camera sees the plate at a steep angle,
        so a plate-wide plane fit is fragile. Instead fit depth = a*u + b*v + c over a ring around
        the point (dropping the foot and reflections as outliers) and evaluate it at the centre."""
        u0, v0 = res["px"]
        h, w = depth.shape
        ys, xs = np.mgrid[max(0, int(v0) - r_out):min(h, int(v0) + r_out + 1),
                          max(0, int(u0) - r_out):min(w, int(u0) + r_out + 1)]
        rr = np.hypot(xs - u0, ys - v0)
        z = depth[ys, xs]
        sel = (rr >= r_in) & (rr <= r_out) & (z > 0)
        if sel.sum() < 40:
            return None
        A = np.c_[xs[sel] - u0, ys[sel] - v0, np.ones(sel.sum())]
        z = z[sel]
        keep = np.ones(len(z), bool)
        for _ in range(4):                                   # trimmed least squares
            coef = np.linalg.lstsq(A[keep], z[keep], rcond=None)[0]
            r = np.abs(A @ coef - z)
            keep = r < max(np.percentile(r[keep], 75), 0.002)
        res["depth_fit_mm"] = float(1000 * np.median(r[keep]))
        return pixel_to_ray(res["px"].reshape(1, 2))[0] * coef[2]     # ray has z = 1, so this is depth


def draw(img, res, tracker):
    """Crosshair on the needle point (green = found now, orange = last known), plate outline."""
    if "px" not in res:
        return img
    col = (0, 255, 0) if res["ok"] else (0, 165, 255)
    u, v = map(int, np.round(res["px"]))
    cv2.polylines(img, [tracker.plate_outline(res["H"]).astype(np.int32)], True, col, 1, cv2.LINE_AA)
    cv2.drawMarker(img, (u, v), (0, 0, 255), cv2.MARKER_CROSS, 28, 2, cv2.LINE_AA)
    cv2.circle(img, (u, v), 6, col, 2, cv2.LINE_AA)
    label = "needle" if res["ok"] else "needle (last seen)"
    if res.get("p_cam") is not None:
        label += f"  {100 * np.linalg.norm(res['p_cam']):.1f} cm"
    cv2.putText(img, label, (u + 12, v - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("set", help="save a reference frame with the needle point marked")
    s.add_argument("color")
    s.add_argument("--needle", required=True, help="u,v pixel of the needle point")
    s.add_argument("--box", required=True, help="x0,y0,x1,y1 box around the needle plate")
    t = sub.add_parser("test", help="locate the needle in a saved frame, write an annotated image")
    t.add_argument("color")
    t.add_argument("depth", nargs="?")
    t.add_argument("--out", default="needle_test.png")
    a = ap.parse_args()

    if a.cmd == "set":
        img = cv2.imread(a.color)
        os.makedirs(REF_DIR, exist_ok=True)
        cv2.imwrite(os.path.join(REF_DIR, "ref.png"), img)
        meta = {"needle_px": [float(x) for x in a.needle.split(",")],
                "plate_box": [int(x) for x in a.box.split(",")],
                "image_size": [img.shape[1], img.shape[0]]}
        with open(os.path.join(REF_DIR, "ref.json"), "w") as f:
            json.dump(meta, f, indent=2)
        tr = NeedleTracker()
        print(f"reference saved: {len(tr.kp_ref)} features on the plate")
    else:
        tr = NeedleTracker()
        img = cv2.imread(a.color)
        res = tr.locate(img)
        print({k: (np.round(v, 2).tolist() if isinstance(v, np.ndarray) and k != "H" else v)
               for k, v in res.items() if k != "H"})
        cv2.imwrite(a.out, draw(img.copy(), res, tr))


if __name__ == "__main__":
    main()
