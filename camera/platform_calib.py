"""Measure the platform the cloth lies on, from a NO-CLOTH camera frame. Saves camera/platform.json
(top height + left/right edge points in the left-arm base frame) and platform.png (overlay).
Rerun after moving anything:   sim/.venv/bin/python camera/platform_calib.py [frame.png depth.npy]
With no args it grabs the viewer's latest frame from the Jetson."""
import json, os, subprocess, sys
import numpy as np, cv2
from scipy.spatial.transform import Rotation as Rot

HERE = os.path.dirname(os.path.abspath(__file__))
HOST = os.environ.get("JETSON", "dwijen@100.87.255.59")
C = json.load(open(os.path.join(HERE, "arm_left_calib.json")))
Rc, tc = Rot.from_rotvec(C["R_cam_base_rotvec"]).as_matrix(), np.array(C["t_cam_base"])
FX, FY, CX, CY = C["fx"], C["fy"], C["cx"], C["cy"]
ROI = (380, 900, 380, 720)     # u0, u1, v0, v1: where the platform sits in the image


def grab(tmp):
    subprocess.run(["ssh", HOST, "cd ~/sewing/camera && cp /tmp/sewing_latest_color.png /tmp/plat.png && .venv/bin/python -c "
                    "\"import numpy as np; np.save('/tmp/plat_d.npy', np.load('/tmp/sewing_latest_depth.npy').astype(np.float32))\""], check=True)
    subprocess.run(["scp", "-q", f"{HOST}:/tmp/plat.png", f"{HOST}:/tmp/plat_d.npy", tmp], check=True)
    return cv2.imread(tmp + "plat.png"), np.load(tmp + "plat_d.npy")


def base_xyz(dep):
    v, u = np.mgrid[0:dep.shape[0], 0:dep.shape[1]]
    cam = np.stack([(u - CX) / FX * dep, (v - CY) / FY * dep, dep], -1)
    return (cam - tc) @ Rc          # = Rc.T @ (p - t) per pixel


def measure(img, dep):
    P = base_xyz(dep); z = P[..., 2]
    d = cv2.medianBlur(dep.astype(np.float32), 5)
    g = np.hypot(cv2.Sobel(d, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(d, cv2.CV_32F, 0, 1, ksize=3)) / 8
    smooth = (dep > 0) & (g < 0.004) & (z > 0.012) & (z < 0.13)
    smooth = cv2.morphologyEx(smooth.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(smooth)
    u0, u1, v0, v1 = ROI; best = None
    for i in range(1, n):
        m = lab[v0:v1, u0:u1] == i
        if m.sum() < 4000:
            continue
        zm = float(np.median(z[lab == i]))
        if best is None or m.sum() > best[2]:      # biggest flat raised surface in the middle
            best = (i, zm, m.sum())
    if best is None:
        raise SystemExit("no platform found (needs a flat surface >1 cm above the table in the middle of the view)")
    hull = np.zeros(dep.shape, np.uint8)
    cv2.fillConvexPoly(hull, cv2.convexHull(np.argwhere(lab == best[0])[:, ::-1].astype(np.int32)), 1)
    zf = cv2.medianBlur(np.where(dep > 0, z, 0).astype(np.float32), 5)
    hull = cv2.dilate(hull, np.ones((15, 15), np.uint8))          # let the edges come from height, not the hull
    mask = (hull > 0) & (zf > best[1] - 0.015) & (zf < best[1] + 0.03)
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0
    rows = [(v, np.nonzero(mask[v])[0]) for v in range(v0, v1, 6)]
    rows = [(v, us[0], us[-1]) for v, us in rows if len(us) >= 30]
    vs = np.array([r[0] for r in rows], float)
    def envelope(us, sign):          # straight edge: robust line fit, then nudge to the outer side (depth holes pull points in)
        keep = np.ones(len(us), bool)
        for _ in range(6):
            a, b = np.polyfit(vs[keep], us[keep], 1); res = sign * (us - (a * vs + b))
            keep = np.abs(res) < max(3 * np.median(np.abs(res[keep])), 4)
        keep = keep | ((res > 0) & (res < 8))
        a, b = np.polyfit(vs[keep], us[keep], 1)
        return a * vs + b
    uL, uR = envelope(np.array([r[1] for r in rows], float), -1), envelope(np.array([r[2] for r in rows], float), 1)
    left, right = [], []
    for v, ul, ur in zip(vs.astype(int), uL, uR):
        for lst, uu in ((left, int(round(ul)) + 3), (right, int(round(ur)) - 3)):
            w = P[v - 2:v + 3, uu - 2:uu + 3].reshape(-1, 3); w = w[dep[v - 2:v + 3, uu - 2:uu + 3].reshape(-1) > 0]
            if len(w):
                lst.append([int(uu), int(v), *np.round(np.median(w, 0), 4).tolist()])
    left = [p for p in left if abs(p[4] - best[1]) < 0.012]      # drop points past the platform's ends
    right = [p for p in right if abs(p[4] - best[1]) < 0.012]
    return mask, best[1], left, right


def main():
    tmp = os.environ.get("SEW_TMP", os.path.join(__import__("tempfile").gettempdir(), "sewing_run", "")); os.makedirs(tmp, exist_ok=True)
    img, dep = (cv2.imread(sys.argv[1]), np.load(sys.argv[2])) if len(sys.argv) > 2 else grab(tmp)
    mask, ztop, left, right = measure(img, dep)
    json.dump({"z_top": round(ztop, 4), "left": left, "right": right}, open(os.path.join(HERE, "platform.json"), "w"), indent=0)
    ov = img.copy(); ov[mask] = (0.5 * ov[mask] + [0, 100, 0]).astype(np.uint8)
    for e, col in ((left, (0, 0, 255)), (right, (255, 0, 0))):
        for p in e:
            cv2.circle(ov, (p[0], p[1]), 3, col, -1)
    cv2.imwrite(tmp + "platform.png", ov)
    L, R = np.array([p[2:] for p in left]), np.array([p[2:] for p in right])
    print(f"platform top z {ztop*100:.1f} cm (base frame); left edge {len(left)} pts, x {L[:,0].min():.3f}..{L[:,0].max():.3f} "
          f"y~{np.median(L[:,1]):.3f}; right edge y~{np.median(R[:,1]):.3f}; overlay {tmp}platform.png")


if __name__ == "__main__":
    main()
