"""Dec 7 method: fit camera pose + tag offset + tag rotation + lift/elbow zero offsets from scratch.
Fresh every time (new arm 2026-12-09): nothing is taken from the old calib file; pan/roll zero offsets = 0.
usage (repo root): ARM=right sim/.venv/bin/python camera/fit_handeye.py DIR [DIR2 ...] [--write]   (frames with roll forced to 0: the tag is on wrist_link)"""
import os, sys, json, importlib.util, numpy as np, cv2
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R
arm = os.environ["ARM"]; dirs = [d for d in sys.argv[1:] if not d.startswith("--")]
spec = importlib.util.spec_from_file_location("p", "camera/pinch_left.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
TAG = m.WRIST_TAG; K = np.array([[m.FX, 0, m.CX], [0, m.FY, m.CY], [0, 0, 1.]])
det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_25h9))
s = 0.02; obj = np.array([[-s/2, s/2, 0], [s/2, s/2, 0], [s/2, -s/2, 0], [-s/2, -s/2, 0]])
P, Q, RT = [], [], []
for D in dirs:
    for p in json.load(open(D + "/poses.json"))["poses"]:
        img = cv2.imread(f"{D}/c{p['i']:02d}.png"); dep = np.load(f"{D}/d{p['i']:02d}.npy").astype(np.float32)
        c, ids, _ = det.detectMarkers(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        if ids is None or TAG not in ids.ravel(): continue
        cr = c[list(ids.ravel()).index(TAG)].reshape(4, 2); u, v = cr.mean(0)
        w = dep[int(v)-3:int(v)+4, int(u)-3:int(u)+4]; w = w[w > 0]
        if not len(w): continue
        z = float(np.median(w)); P.append([(u-m.CX)/m.FX*z, (v-m.CY)/m.FY*z, z])
        qd = dict(zip(m.J, p["q_deg"])); qd["wrist_roll"] = 0.0; Q.append(m.to_urdf(qd) - m.DQ)   # raw radians, no old offsets
        _, rv, _ = cv2.solvePnP(obj, cr, K, None, flags=cv2.SOLVEPNP_IPPE_SQUARE); RT.append(R.from_rotvec(rv.ravel()))
P, Q = np.array(P), np.array(Q); print(arm, len(P), "frames with the tag", flush=True)
W = 0.02
def unpack(x): return R.from_rotvec(x[:3]), x[3:6], x[6:9], R.from_rotvec(x[9:12]), np.r_[0.0, x[12], x[13], 0.0, 0.0]   # wrist_flex zero NOT fittable (tag is on wrist_link, after that joint): 0
def res(x, rot=True):
    Rc, tc, off, Ro, dq = unpack(x); out = []
    for q, p, rt in zip(Q, P, RT):
        T = m.ik.fk(q + dq)
        out.append(Rc.as_matrix() @ (T[:3, :3] @ off + T[:3, 3]) + tc - p)
        if rot: out.append(W * ((Rc * R.from_matrix(T[:3, :3]) * Ro).inv() * rt).as_rotvec())
    return np.concatenate(out)
best = None
STARTS = [(rv, np.array([0, 0, 0.4]), np.zeros(3)) for rv in R.random(16, random_state=3).as_rotvec()]   # from scratch
for k, (rv, t0, o0) in enumerate(STARTS):
    for ro in R.random(3, random_state=k).as_rotvec():
        x0 = np.r_[rv, t0, o0, ro, 0.0, 0.0]
        r = least_squares(res, x0, loss="soft_l1", f_scale=0.004, max_nfev=400)
        if best is None or r.cost < best.cost: best = r
x = best.x; rr = res(x).reshape(-1, 2, 3)
ep = 1000 * np.linalg.norm(rr[:, 0], axis=1); er = np.degrees(np.linalg.norm(rr[:, 1], axis=1) / W)
Rc, tc, off, Ro, dq = unpack(x)
rms = np.sqrt((ep**2).mean())
print(f"{arm}: tag pos err rms {rms:.1f} mm max {ep.max():.1f} | rot rms {np.sqrt((er**2).mean()):.1f} deg | dq lift/elbow deg {np.degrees(dq[1:3]).round(1)} | tag off mm {(1000*off).round()}", flush=True)
rot_rms = np.sqrt((er**2).mean())   # tag offset is from grasp_center (gripper tip), so ~0.10-0.15 m is normal
sane = (rms < 8 and rot_rms < 6 and np.linalg.norm(off) < 0.2) or (os.environ.get("POS_ONLY") and rms < 8 and np.linalg.norm(off) < 0.2)
print("SANE" if sane else "NOT SANE (tag offset / joint offsets implausible or error too big): not written", flush=True)
if not sane:                # user 2026-12-10: a bad fit is never written; calib_both.sh recaptures instead
    sys.exit(2 if os.environ.get("STRICT") else 0)
if "--write" in sys.argv:
    f = f"camera/arm_{arm}_calib.json"; C = json.load(open(f))
    dq = (np.asarray(dq) + np.pi) % (2 * np.pi) - np.pi   # same angle, kept within +-180 deg
    C.update(R_cam_base_rotvec=Rc.as_rotvec().tolist(), t_cam_base=tc.tolist(), tag_off_m=off.tolist(), dq_rad=dq.tolist())
    C["note"] = f"{arm} arm: Dec-7-method refit 2026-12-09 from {', '.join(os.path.basename(d) for d in dirs)}, rms {rms:.1f} mm, fresh fit (new arm), roll 0"
    json.dump(C, open(f, "w"), indent=1); print("wrote", f)
