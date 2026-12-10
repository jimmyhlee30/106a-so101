"""Left arm pinches the cloth's left edge (beside tag 5), lifts 5 cm, goes home, torque off.
Runs on the Mac (needs placo from sim/.venv); drives the arm through arm_server.py over ssh.

    sim/.venv/bin/python camera/pinch_left.py [--dry] [--lift 0.05]

Steps: open gripper -> hover above the pinch point -> correct with tag 4 (camera sees where the
wrist really is vs where the calibration says) -> down to the cloth -> close -> lift -> home.
"""
import argparse, json, os, subprocess, sys
import numpy as np, cv2
from scipy.spatial.transform import Rotation as Rot

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "sim")]
import cloth_markers
from ik import ArmIK

HOST = os.environ.get("JETSON", "dwijen@100.87.255.59")   # Tailscale; at the lab dwijen@dwijen.local also works
TMP = os.environ.get("SEW_TMP", os.path.join(__import__("tempfile").gettempdir(), "sewing_run", ""))   # trigger files + snapshots
os.makedirs(TMP, exist_ok=True)
J = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
ARM = os.environ.get("ARM", "left")          # ARM=right: same pinch with the right arm on the cloth's right edge
LIM = {"left": np.array([100, 100, 97, 100, 175]),     # lerobot deg; each arm's real calibrated range minus a margin
       "right": np.array([100, 100, 96, 85, 175])}[ARM]
WRIST_TAG, NEAR_TAG = {"left": (4, 5), "right": (3, 7)}[ARM]
RENV = "ARM=right " if ARM == "right" else ""
C = json.load(open(os.path.join(HERE, f"arm_{ARM}_calib.json")))
_CL = json.load(open(os.path.join(HERE, "arm_left_calib.json")))      # platform.json is in the left arm's frame
_RL, _tL = Rot.from_rotvec(_CL["R_cam_base_rotvec"]).as_matrix(), np.array(_CL["t_cam_base"])
Rc, tc = Rot.from_rotvec(C["R_cam_base_rotvec"]).as_matrix(), np.array(C["t_cam_base"])
DQ, OFF = np.array(C["dq_rad"]), np.array(C["tag_off_m"])
FX, FY, CX, CY = C["fx"], C["fy"], C["cx"], C["cy"]
GRIP_OPEN, GRIP_CLOSED = {"left": 45.0, "right": 70.0}[ARM], {"left": 0.0, "right": 2.0}[ARM]   # user 2026-12-10: left opened too wide; left jaws left a gap at 2
ik = ArmIK()
for _i, (_j, _l) in enumerate(zip(J, LIM)):
    if _j in ("shoulder_lift", "elbow_flex", "wrist_flex"):
        ik.robot.set_joint_limits(_j, np.radians(-_l) + DQ[_i], np.radians(_l) + DQ[_i])


class Remote:
    def __init__(self):
        self.p = subprocess.Popen(["ssh", HOST, f"cd ~/sewing/camera && {RENV}~/lerobot-env/bin/python -u arm_server.py"],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        self.first = self._get()
        if "grip_regs" in self.first:
            print("gripper registers:", self.first["grip_regs"], flush=True); self.first = self._get()

    def _get(self):
        for line in self.p.stdout:
            if line.startswith("{"):
                return json.loads(line)
        raise RuntimeError("arm server ended")

    def __call__(self, **c):
        self.p.stdin.write(json.dumps(c) + "\n"); self.p.stdin.flush()
        return self._get()

    def frame(self):
        self(op="frame")
        subprocess.run(["scp", "-q", "-o", "ControlMaster=auto", "-o", f"ControlPath={TMP}cm-%C", "-o", "ControlPersist=600", f"{HOST}:/tmp/srv.png", f"{HOST}:/tmp/srv_d.npy", TMP], check=True)
        return cv2.imread(TMP + "srv.png"), np.load(TMP + "srv_d.npy")

    def quit(self):
        try:
            self(op="quit"); print(self._get())
        except Exception as e:
            print("quit:", e)


def cam_pt(dep, u, v, r=4):
    w = dep[int(v) - r:int(v) + r + 1, int(u) - r:int(u) + r + 1]; w = w[w > 0]
    z = float(np.median(w)); return np.array([(u - CX) / FX * z, (v - CY) / FY * z, z])


def to_urdf(qd): return np.radians([qd[j] for j in J]) + DQ
ROLL_FLIP = False  # True rolls the wrist 180 deg (swaps which jaw is on top); the unflipped plan has the moving jaw on top
                   # (grasp_center lies on the roll axis, so the grip point doesn't move)


def to_cmd(q, grip):
    d = np.degrees(q - DQ)
    if ROLL_FLIP:
        d[4] = (d[4] + 180 + 180) % 360 - 180
    return {**{j: float(a) for j, a in zip(J, d)}, "gripper": grip}


def solve(target, q_from):
    """IK for grasp_center at target (base frame): prefer fingers down, stay inside limits, smallest move."""
    best = None
    for pf in [np.array([0, 0, -1.0]), np.array([0.5, -0.5, -0.7]), np.array([0.7, 0, -0.7]), None]:
        r = ik.solve(target, q_from, prefer_finger=pf)
        if not r.ok or np.any(np.abs(np.degrees(r.q - DQ)) > LIM):
            continue
        d = np.abs(np.degrees(r.q - q_from)).max()
        if best is None or d < best[0]:
            best = (d, r.q)
    if best is None:
        raise RuntimeError(f"no IK inside joint limits for {target.round(3)}")
    return best[1]


def ray_plane(u, v, z_base):
    """Base-frame point where the camera ray through pixel (u, v) meets the plane z = z_base."""
    o = Rc.T @ (-tc); d = Rc.T @ np.array([(u - CX) / FX, (v - CY) / FY, 1.0])
    return o + d * (z_base - o[2]) / d[2]


RELAX = float(os.environ.get("RELAX", "1"))   # RELAX=6: accept IK this many times further off (try anyway)
def solve_axes(target, q_from, finger, pos_tol=0.004, axis_tol=0.2):
    pos_tol *= RELAX; axis_tol *= 1 if RELAX >= 1e6 else min(RELAX, 2.5)   # always-try: position may be off, fingers stay flat (side approach)
    up = np.array([0, 0, 1.0]); opening = up - (up @ finger) * finger; opening /= np.linalg.norm(opening)
    r = ik.solve(target, q_from, finger=finger, opening=opening); solve_axes.last = r.q   # kept so plan_side can always try
    if pos_tol < 0.02 * RELAX and pos_tol > 1:                          # always-try mode: remember how far off we are
        solve_axes.worst = max(getattr(solve_axes, "worst", 0.0), r.pos_err) if pos_tol < 0.005 * RELAX else getattr(solve_axes, "worst", 0.0)
    if r.pos_err > pos_tol or r.axis_err > axis_tol or np.any(np.abs(np.degrees(r.q - DQ)) > LIM):
        raise RuntimeError(f"side approach: no IK for {np.round(target, 3)} (err {r.pos_err*1000:.1f} mm, axis {r.axis_err:.2f} rad)")
    return r.q


def plan_flat(det, dep, q0, a, shift=np.zeros(3)):
    """Fingers level (as flat as reachable), fixed jaw under the overhang, moving jaw on top.
    Uses platform.json (platform_calib.py, no-cloth photo): slide sideways from outside the cloth edge
    until the jaw tip is a.margin outside the platform edge, close, lift straight up."""
    global RELAX
    if os.environ.get("FAST", "1") != "0" and RELAX < 1e6:            # fast: tilt 0..20 deg, fingers held, take the closest
        RELAX, keep, t0, best = 1e9, RELAX, a.tilt, None
        try:
            for tilt in range(int(t0), 21, 5):
                a.tilt = tilt; solve_axes.worst = 0.0
                try:
                    qs = plan_flat(det, dep, q0, a, shift)
                except RuntimeError:
                    continue
                if best is None or solve_axes.worst < best[0]:
                    best = (solve_axes.worst, tilt, qs)
                if solve_axes.worst < 0.004:
                    break
            if best is None:
                raise RuntimeError(f"no pinch plan along the {ARM} edge")
            print(f"{ARM}: using tilt {best[1]} deg, grip within {best[0]*1000:.0f} mm of target", flush=True)
            return best[2]
        finally:
            RELAX, a.tilt = keep, t0
    # ALL positions live from this camera frame (no platform.json): platform top = cloth height near this
    # arm's pinch row, edge = live cloth edge 30 px (~2 cm overhang) inside, rows around the pinch row
    mask = np.asarray(det["mask"]).astype(bool)
    vp = int(round(det["pinch"][ARM]["pinch_px"][1])) if det.get("pinch", {}).get(ARM) else int(det["tags"][NEAR_TAG]["px"][1])
    vv, uu = np.nonzero(mask[max(0, vp - 40):vp + 41] & (dep[max(0, vp - 40):vp + 41] > 0)); vv = vv + max(0, vp - 40)
    zz = dep[vv, uu]; Pc = (np.stack([(uu - CX) / FX * zz, (vv - CY) / FY * zz, zz], 1) - tc) @ Rc
    zs = []                                                           # cloth top right at this arm's cloth edge (outer 30 px)
    for v in range(max(0, vp - 40), min(mask.shape[0], vp + 41), 2):
        us = np.nonzero(mask[v])[0]
        for u in (us[:30] if ARM == "left" else us[::-1][:30]):
            if dep[v, u] > 0:
                zs.append(float((Rc.T @ (cam_pt(dep, u, v, 1) - tc))[2]))
    z_live = float(np.median(zs))
    print(f"{ARM}: cloth top at its edge z {100 * z_live:.1f} cm (camera, this frame)", flush=True)
    rows = np.nonzero(mask.any(1))[0]; hgt = rows.max() - rows.min()   # this side edge over the cloth's whole length,
    E = []                                                            # corners (top/bottom 15%) skipped
    for v in range(int(rows.min() + 0.15 * hgt), int(rows.max() - 0.15 * hgt) + 1, 6):
        us = np.nonzero(mask[v])[0]
        if len(us):
            un = us[0] + 30 if ARM == "left" else us[-1] - 30
            E.append((int(un), v, ray_plane(un, v, z_live)))
    for _ in range(3):                                                # drop points off the straight edge line
        A = np.array([[e[1], 1.0] for e in E]); k = np.linalg.lstsq(A, [e[0] for e in E], rcond=None)[0]
        r = np.abs(A @ k - [e[0] for e in E]); E = [e for e, x in zip(E, r) if x <= max(6.0, 2 * np.median(r))]
    if len(E) < 5:
        raise RuntimeError(f"{ARM}: cloth side edge not seen")
    xy = np.array([b[:2] for _, _, b in E]); xy0 = xy - xy.mean(0)
    along = np.r_[np.linalg.svd(xy0)[2][0], 0]
    out = np.array([-along[1], along[0], 0])
    cen = np.median(Pc[:, :2], 0)                                       # live cloth centre
    if (xy.mean(0) - cen) @ out[:2] < 0:
        out = -out                                                      # away from the platform
    print(f"{ARM}: along {np.round(along, 2)} out {np.round(out, 2)} edge pts {len(E)} rows {E[0][1]}..{E[-1][1]} u {[e[0] for e in E]}", flush=True)
    v5 = det["tags"][NEAR_TAG]["px"][1]; mask = det["mask"]
    if det.get("pinch", {}).get(ARM):                                    # aim at the viewer's red "pinch" point for this arm
        v5 = det["pinch"][ARM]["pinch_px"][1]
    cands = []
    for u, v, b in sorted(E, key=lambda e: abs(e[1] - v5))[::2]:
        us = np.nonzero(mask[v])[0]
        if not len(us):
            continue
        c = ray_plane(us[0] if ARM == "left" else us[-1], v, b[2] + 0.002)
        over = (c - b) @ out
        if os.environ.get("ASSUME_OVER", "0.02"):
            over = float(os.environ.get("ASSUME_OVER", "0.02"))                      # user: always assume this much overhang
        if over < a.margin + 0.008:
            continue                                                    # not enough cloth hanging over here
        cands.append((b, over))
    if not cands:
        raise RuntimeError(f"no overhang found along the platform's {ARM} edge: let ~2-3 cm of cloth hang over it")
    zj = a.jaw_z
    plan_flat.z_plat = float(np.median([b[2] for b, _ in cands]))
    def waypoints(b, over):
        tip = b + out * a.margin + [0, 0, zj]
        st = b + out * (over + a.outside) + [0, 0, zj]
        pts = [("pre", st + out * 0.05 + [0, 0, 0.01]), ("low", st)]   # come in from the side, not from above
        pts += [(f"slide{k}", st + (tip - st) * k / a.steps) for k in range(1, a.steps + 1)]
        return [(n, t + shift) for n, t in pts]
    def finger_at(t, tilt):
        rad = t.copy(); rad[2] = 0; rad /= np.linalg.norm(rad)
        return rad * np.cos(np.radians(tilt)) - np.array([0, 0, np.sin(np.radians(tilt))])
    for tilt in range(int(a.tilt), int(os.environ.get("MAX_TILT", 21) if RELAX < 1e6 else int(a.tilt) + 1), 5):
        for b, over in cands:
            pts = waypoints(b, over); f = finger_at(pts[-1][1], tilt)
            try:
                solve_axes(pts[-1][1], q0, f); solve_axes(pts[1][1], q0, f)
            except RuntimeError:
                continue
            qs, q = [], q0
            try:
                for n, t in pts[1:]:
                    q = solve_axes(t, q, f); qs.append((n, q))
                for pt in [tilt, tilt + 15, tilt + 30, tilt + 45]:             # pre is in the air: any angle
                    try:
                        qs.insert(0, ("pre", solve_axes(pts[0][1], qs[0][1], finger_at(pts[0][1], pt), 0.01, 0.3))); break
                    except RuntimeError:
                        pass
                if qs[0][0] != "pre":
                    continue
            except RuntimeError:
                continue
            top = pts[-1][1]; n = max(1, int(round(a.lift / 0.02)))
            for k in range(1, n + 1):
                try:
                    q = solve_axes(top + [0, 0, a.lift * k / n], q, f, 0.004, 0.06 if RELAX < 1e6 else 0.2); qs.append((f"lift{k}", q))
                except RuntimeError:
                    print(f"lift stops at {100 * a.lift * (k - 1) / n:.0f} cm"); break
            if not qs[-1][0].startswith("lift") and RELAX < 1e6:
                continue
            if os.environ.get("MOVES3") == "1":                 # user's 3 moves: side pose, rotate ONE joint, pinch
                il = [n for n, _ in qs].index("low"); ql = qs[il][1]; tip = pts[-1][1]; best = None
                for j in (0, 3, 1, 2):
                    for d in np.radians(np.arange(-40, 40.5, 0.5)):
                        qq = ql.copy(); qq[j] += d
                        e = np.linalg.norm(ik.fk(qq)[:3, 3] - tip)
                        if best is None or e < best[0]:
                            best = (e, j, d)
                e, j, d = best
                sl = [(f"slide{k}", ql + np.eye(len(ql))[j] * d * k / a.steps) for k in range(1, a.steps + 1)]
                qs = [x for x in qs if not x[0].startswith("slide")]
                qs[il + 1:il + 1] = sl
                print(f"{ARM}: 3 moves: side pose, rotate {J[j]} by {np.degrees(d):.1f} deg (tip off {e*1000:.0f} mm), pinch", flush=True)
            print(f"pinch at platform edge {np.round(b, 3)} (r {np.hypot(*b[:2]):.3f}), overhang {over*100:.1f} cm, "
                  f"fingers tilted {tilt} deg, jaw tip {a.margin*100:.1f} cm outside the platform edge")
            return qs
    if os.environ.get("ALWAYS_TRY", "1") != "0" and RELAX < 1e6:                  # user: never give up, go to the closest IK
        print(f"{ARM}: no exact pinch, trying closest reachable", flush=True)
        RELAX, keep = 1e9, RELAX
        try:
            return plan_flat(det, dep, q0, a, shift)
        finally:
            RELAX = keep
    raise RuntimeError(f"no reachable pinch along the {ARM} edge")


FWD = None      # set live each run by pinch_both: horizontal direction from the cloth to the needle (this arm's frame)
MORE_IN = float(os.environ.get("MORE_IN", {"left": 0.045, "right": 0.015}[ARM]))   # grip this much further in from the pinch point, onto the cloth (m); user: left a bit more


def plan_side(det, dep, q0, a, side_m=0.10):
    """User's 4 steps: 1) pinch location = viewer's pinch point (camera, this frame); 2) 5 cm to the side of it
    (away from the cloth); 3) go under (grasp centre a.jaw_z below the cloth top); 4) rotate ONE joint so the open
    jaws come around the cloth edge (one jaw under, one over), then pinch. Always returns a plan (closest IK)."""
    global RELAX
    mask = np.asarray(det["mask"]).astype(bool)
    pu, pv = det["pinch"][ARM]["pinch_px"]
    zs = []
    for v in range(max(0, int(pv) - 40), min(mask.shape[0], int(pv) + 41), 2):
        us = np.nonzero(mask[v])[0]
        for u in (us[:30] if ARM == "left" else us[::-1][:30]):
            if dep[v, u] > 0:
                zs.append(float((Rc.T @ (cam_pt(dep, u, v, 1) - tc))[2]))
    z_top = float(np.median(zs)); plan_flat.z_plat = plan_side.z_plat = z_top
    P = ray_plane(pu, pv, z_top)                                        # 1) pinch location
    vv, uu = np.nonzero(mask & (dep > 0)); zz = dep[vv, uu]
    cen = np.median((np.stack([(uu - CX) / FX * zz, (vv - CY) / FY * zz, zz], 1) - tc) @ Rc, 0)
    f = fwd_dir().copy(); f[2] = 0; f /= np.linalg.norm(f)
    out = np.array([-f[1], f[0], 0.0])
    if (P - cen)[:2] @ out[:2] < 0:
        out = -out                                                      # away from the cloth
    G = P + np.array([0, 0, a.jaw_z])                                   # 3) under
    G = G - MORE_IN * out                                               # user 2026-12-09: both a tiny bit more in
    if ARM == "left":
        G = G - 0.01 * f                                                # user 2026-12-10: left pinch toward the camera (was +1 cm toward the machine)
    Sd = G + side_m * out                                               # 2) 5 cm to the side
    keep = RELAX; RELAX = 1e9; best = None
    try:
        for force in (False, True):                                     # never fail: 2nd pass uses the closest IK anyway
            if best is not None:
                break
            for tilt in range(0, 21, 5):
                rad = Sd.copy(); rad[2] = 0; rad /= np.linalg.norm(rad)
                fing = rad * np.cos(np.radians(tilt)) - np.array([0, 0, np.sin(np.radians(tilt))])
                solve_axes.worst = 0.0
                try:
                    ql = solve_axes(Sd, q0, fing)
                except RuntimeError as ex:
                    if not force:
                        continue
                    ql = solve_axes.last; print(f"{ARM}: tilt {tilt} forced (closest IK, {ex})", flush=True)
                e0 = np.linalg.norm(ik.fk(ql)[:3, 3] - Sd)
                rb = None                                                   # 4) ONE joint brings the jaws to G
                for j in (0, 3, 1, 2):
                    for d in np.radians(np.arange(-40, 40.5, 0.5)):
                        qq = ql.copy(); qq[j] += d
                        e = np.linalg.norm(ik.fk(qq)[:3, 3] - G)
                        if rb is None or e < rb[0]:
                            rb = (e, j, d)
                sc = e0 + rb[0]
                if best is None or sc < best[0]:
                    best = (sc, tilt, ql, rb, e0, fing)
                if sc < 0.006:
                    break
        sc, tilt, ql, (e, j, d), e0, fing = best
        inw = lambda dd: float((ik.fk(ql)[:3, 3] - ik.fk(ql + np.eye(len(ql))[j] * dd)[:3, 3]) @ out)   # how far in
        went = inw(d); d *= max(0.0, went - (0.02 if ARM == "left" else 0.0)) / max(went, 1e-6)   # user: LEFT went ~3 cm too far in -> stop 3 cm sooner
        e = float(np.linalg.norm(ik.fk(ql + np.eye(len(ql))[j] * d)[:3, 3] - G)); print(f"{ARM}: rotation goes {100 * inw(d):.1f} cm in (was {100 * went:.1f})", flush=True)
        qp = ql                                                          # above the side spot, then straight down
        for up in (0.04, 0.03, 0.02, 0.01):                              # never fail: lower "pre" if +4 cm has no IK
            try:
                qp = solve_axes(Sd + [0, 0, up], ql, fing, 0.01, 0.3); break
            except RuntimeError:
                print(f"{ARM}: no IK {100 * up:.0f} cm above side spot", flush=True)
        qs = [("pre", qp), ("low", ql)]
        qs += [(f"slide{k}", ql + np.eye(len(ql))[j] * d * k / 4) for k in range(1, 5)]
        if True:                                                         # both arms (left added 2026-12-09: pan-only swing missed by 5 cm) ->
            qe = qs[-1][1]; Te = ik.fk(qe)                               # finish the move to the pinch point G with IK
            for k in (1, 2):
                t = Te[:3, 3] + (G - Te[:3, 3]) * k / 2
                try:
                    qe = solve_axes(t, qe, Te[:3, 0], 0.004, 0.3)
                except RuntimeError:
                    qe = solve_axes.last                                 # always try: closest IK
                qs.append((f"slide{4 + k}", qe))
            print(f"{ARM}: finish move -> jaws {1000 * np.linalg.norm(ik.fk(qe)[:3, 3] - G):.0f} mm from the pinch point (was {1000 * e:.0f})", flush=True)
        qg = qs[-1][1]; Tg = ik.fk(qg); q = qg; n = max(1, int(round(a.lift / 0.02)))
        for k in range(1, n + 1):
            try:
                q = solve_axes(Tg[:3, 3] + [0, 0, a.lift * k / n], q, Tg[:3, 0], 0.004, 0.2); qs.append((f"lift{k}", q))
            except RuntimeError:
                break
        if not qs[-1][0].startswith("lift"):
            qs.append(("lift1", qg))
    finally:
        RELAX = keep
    print(f"{ARM}: pinch point {np.round(P, 3)} (cloth top {100 * z_top:.1f} cm); side spot {100 * side_m:.0f} cm out, {100 * -a.jaw_z:.0f} cm under; "
          f"fingers tilt {tilt} deg (side spot within {1000 * e0:.0f} mm); rotate {J[j]} {np.degrees(d):+.1f} deg -> "
          f"jaws {1000 * e:.0f} mm from the pinch point", flush=True)
    return qs


def fwd_dir():
    """Toward the sewing machine, in this arm's frame: live FWD if set, else the old Dec 7 platform template."""
    if FWD is not None:
        return FWD
    plat = json.load(open(os.path.join(HERE, "platform.json")))
    xy = np.array([p[2:4] for p in plat["left"]]); d = np.r_[np.linalg.svd(xy - xy.mean(0))[2][0], 0]
    d = d if d[0] > 0 else -d
    return Rc.T @ _RL @ d


def cloth_lifted(img, dep, q, z_plat, near=0.06, rise=0.02, min_px=400):
    """True if cloth is hanging near the gripper well above the platform (camera check after the lift)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    white = (hsv[..., 2] > 150) & (hsv[..., 1] < 60) & (dep > 0)
    v, u = np.nonzero(white)
    z = dep[v, u]; cam = np.stack([(u - CX) / FX * z, (v - CY) / FY * z, z], 1)
    P = (cam - tc) @ Rc
    g = ik.fk(q)[:3, 3]
    n = int(((np.hypot(*(P[:, :2] - g[:2]).T) < near) & (P[:, 2] > z_plat + rise)).sum())
    print(f"  cloth check: {n} cloth pixels within {near*100:.0f} cm of the gripper and >{rise*100:.0f} cm above the platform")
    return n >= min_px


def tag4_error(img, dep, q):
    """Where the camera sees tag 4 minus where the calibration puts it, in the base frame (m)."""
    tags = cloth_markers.decode_tags(img)
    if WRIST_TAG not in tags:
        return None
    for j, a in zip(J, q): ik.robot.set_joint(j, a)
    ik.robot.update_kinematics()
    T = ik.robot.get_T_world_frame("wrist_link")
    pred = Rc @ (T[:3, :3] @ OFF + T[:3, 3]) + tc
    return Rc.T @ (cam_pt(dep, *tags[WRIST_TAG]) - pred)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry", action="store_true")
    ap.add_argument("--hold", action="store_true", help="stay gripped at the top until the file TMP/release_<arm> exists (max 10 min)")
    ap.add_argument("--lift", type=float, default=0.08); ap.add_argument("--hover", type=float, default=0.05)
    ap.add_argument("--depth", type=float, default=0.008, help="grasp centre height above the cloth when closing")
    ap.add_argument("--top", action="store_true", help="old top-down pinch instead of the side slide")
    ap.add_argument("--jaw-z", type=float, default=0.0, help="grasp centre height relative to the platform top (m); the fixed jaw top face is 8 mm below it")
    ap.add_argument("--margin", type=float, default=0.008, help="jaw tip stops this far outside the platform edge (m)")
    ap.add_argument("--tilt", type=float, default=0, help="flattest finger tilt to try first (deg)")
    ap.add_argument("--steps", type=int, default=2, help="slide in this many steps")
    ap.add_argument("--outside", type=float, default=0.015, help="start this far outside the cloth edge (m)")
    ap.add_argument("--tries", type=int, default=3, help="re-look and retry this many times if the camera sees no cloth lifted")
    ap.add_argument("--retry-in", type=float, default=0.01, help="each retry grips this much deeper (m)")
    a = ap.parse_args()
    os.makedirs(TMP, exist_ok=True)
    if True:    # plan from the viewer's latest frame + a torque-off joint read
        subprocess.run(["ssh", HOST, "cd ~/sewing/camera && cp /tmp/sewing_latest_color.png /tmp/srv.png && "
                        ".venv/bin/python -c \"import numpy as np; np.save('/tmp/srv_d.npy', np.load('/tmp/sewing_latest_depth.npy').astype(np.float32))\""], check=True)
        subprocess.run(["scp", "-q", f"{HOST}:/tmp/srv.png", f"{HOST}:/tmp/srv_d.npy", TMP], check=True)
        img, dep = cv2.imread(TMP + "srv.png"), np.load(TMP + "srv_d.npy")
        out = subprocess.run(["ssh", HOST, f"cd ~/sewing/camera && {RENV}~/lerobot-env/bin/python arm_io.py read 2>/dev/null | tail -1"],
                             capture_output=True, text=True).stdout
        import ast; q0 = to_urdf(ast.literal_eval(out)); arm = None
    try:
        det = cloth_markers.detect(img, dep, FX)
        if det is None or not det.get("tags"):
            raise RuntimeError("cloth / tags not found: not moving")
        if det["tags"][NEAR_TAG]["how"] == "predicted":
            raise RuntimeError("tag 5 or 7 is hidden (only guessed from the others): lay the cloth flat so both "
                               "top tags are visible. Not moving.")
        if not a.top:
            plan = plan_flat(det, dep, q0, a)
            for name, q in plan:
                print(f"  {name:7s}", np.round(np.degrees(q - DQ), 1), "pos", np.round(ik.fk(q)[:3, 3], 3))
            if a.dry:
                return
            import time
            arm = Remote(); t0 = time.time()
            def snap(name):
                try:
                    im, d = arm.frame(); cv2.imwrite(TMP + name + ".png", im); np.save(TMP + name + "_d.npy", d)
                    print("photo:", TMP + name + ".png", flush=True); return im, d
                except Exception as e:
                    print("no photo", name, e); return None, None
            for attempt in range(1, a.tries + 1):
                if attempt > 1:                       # fresh look at the cloth + where the arm is, grip a bit deeper
                    a.margin -= a.retry_in
                    img, dep = arm.frame(); q_now = to_urdf(arm(op="read")["q"])
                    det = cloth_markers.detect(img, dep, FX)
                    if det is None or not det.get("tags"):
                        print("retry: cloth not found, stopping"); break
                    try:
                        plan = plan_flat(det, dep, q_now, a)
                    except RuntimeError as ex:
                        print("retry: no plan:", ex); break
                    print(f"--- attempt {attempt}: jaw tip {a.margin * 100:.1f} cm outside the platform edge", flush=True)
                arm(op="move", q=to_cmd(plan[0][1], GRIP_OPEN), speed=40)                    # 1) to the spot, jaws open
                names = [n for n, _ in plan]; il = names.index("low")
                for name, q in plan[1:il + 1]:
                    arm(op="move", q=to_cmd(q, GRIP_OPEN), speed=25)
                # correct with the wrist tag: where the wrist really is vs where the calibration says
                try:
                    img2, dep2 = arm.frame(); e = tag4_error(img2, dep2, to_urdf(arm(op="read")["q"]))
                except Exception as ex:
                    e = None; print("no wrist-tag check:", ex)
                if e is not None and np.linalg.norm(e[:2]) < 0.05:
                    e[2] = np.clip(e[2], -0.03, 0.03)
                    print("wrist-tag correction (mm, base frame):", np.round(1000 * e, 1), flush=True)
                    plan = plan_flat(det, dep, to_urdf(arm(op="read")["q"]), a, shift=-e)
                    arm(op="move", q=to_cmd(plan[il][1], GRIP_OPEN), speed=15)
                else:
                    print("no wrist-tag correction:", None if e is None else np.round(1000 * e))
                for name, q in plan[il + 1:]:
                    if name.startswith("slide"):
                        arm(op="move", q=to_cmd(q, GRIP_OPEN), speed=25)                 # 2) slide under
                snap(f"{ARM}_before_close")
                grip_q = [q for n, q in plan if n.startswith("slide")][-1]
                lifts = [q for n, q in plan if n.startswith("lift")]
                r = arm(op="move", q=to_cmd(grip_q, GRIP_CLOSED), speed=60)              # 3) close
                print("gripper after close command:", round(r["q"]["gripper"], 1), "(asked", GRIP_CLOSED, ")", flush=True)
                for q in lifts:
                    arm(op="move", q=to_cmd(q, GRIP_CLOSED), speed=20)                   #    lift straight up
                im3, d3 = snap(f"{ARM}_lifted_try{attempt}")
                ok = im3 is not None and cloth_lifted(im3, d3, lifts[-1], plan_flat.z_plat)
                print(f"attempt {attempt}: {'GRIPPED' if ok else 'missed'} ({time.time() - t0:.0f} s)", flush=True)
                if ok or attempt == a.tries:          # last try: keep whatever it has (the camera check can be wrong)
                    break
                arm(op="move", q=to_cmd(lifts[-1], GRIP_OPEN), speed=60)                 # let go, back above, retry
            if a.hold:
                rel = TMP + f"release_{ARM}"
                if os.path.exists(rel):
                    os.remove(rel)
                print(f"HOLDING (touch {rel} to let go; write {{\"dz\": m, \"fwd\": m}} to {TMP}cmd_{ARM} to move)", flush=True)
                t2 = time.time(); cf = TMP + f"cmd_{ARM}"
                while not os.path.exists(rel) and time.time() - t2 < 1800:
                    if os.path.exists(cf):
                        time.sleep(0.1)
                        try:
                            c = json.load(open(cf))
                        except Exception:
                            continue
                        os.remove(cf)
                        q = to_urdf(arm(op="read")["q"]); T = ik.fk(q); p0, f = T[:3, 3], T[:3, 0]
                        d = np.array([0, 0, c.get("dz", 0.0)]) + c.get("fwd", 0.0) * fwd_dir()
                        n = max(1, int(np.ceil(np.linalg.norm(d) / 0.01)))
                        for k in range(1, n + 1):                      # 1 cm steps, gripper angle kept
                            try:
                                q = solve_axes(p0 + d * k / n, q, f, 0.006, 0.08)
                            except RuntimeError as ex:
                                print(f"move stops after {k - 1} cm: {ex}", flush=True); break
                            arm(op="move", q=to_cmd(q, GRIP_CLOSED), speed=20)
                        print(f"MOVED {c} -> grip at {np.round(ik.fk(q)[:3, 3], 3)}", flush=True)
                        lifts = [q]
                    time.sleep(0.2)
                if os.path.exists(rel):
                    os.remove(rel)
                print("releasing", flush=True)
            else:
                time.sleep(4)
            arm(op="move", q=to_cmd(lifts[-1], GRIP_OPEN), speed=60)
            arm(op="move", q=to_cmd(plan[0][1], GRIP_OPEN), speed=40)
            return
        p = det["pinch"]["left"]; u, v = p["pinch_px"]
        pin = Rc.T @ (cam_pt(dep, u, v) - tc)
        print(f"pinch pixel ({u:.0f},{v:.0f}) via tag 5 ({p['how']}) -> base {np.round(pin, 3)}")
        q_h = solve(pin + [0, 0, a.hover], q0)
        q_d = solve(pin + [0, 0, a.depth], q_h)
        q_l = solve(pin + [0, 0, a.depth + a.lift], q_d)
        for name, q in [("hover", q_h), ("down", q_d), ("lift", q_l)]:
            print(f"  {name:5s}", np.round(np.degrees(q - DQ), 1), "finger", np.round(ik.fk(q)[:3, 0], 2))
        if a.dry:
            return
        arm(op="move", q=to_cmd(q0, GRIP_OPEN), speed=40)                # open gripper in place
        arm(op="move", q=to_cmd(q_h, GRIP_OPEN), speed=15)
        img2, dep2 = arm.frame()
        e = tag4_error(img2, dep2, to_urdf(arm(op="read")["q"]))
        if e is not None and np.linalg.norm(e) < 0.04:
            print("tag-4 correction (mm):", np.round(1000 * e, 1))
            pin = pin - e
            q_h = solve(pin + [0, 0, a.hover], q_h); arm(op="move", q=to_cmd(q_h, GRIP_OPEN), speed=10)
            q_d = solve(pin + [0, 0, a.depth], q_h); q_l = solve(pin + [0, 0, a.depth + a.lift], q_d)
        else:
            print("no tag-4 correction", None if e is None else np.round(1000 * e))
        arm(op="move", q=to_cmd(q_d, GRIP_OPEN), speed=8)
        arm(op="move", q=to_cmd(q_d, GRIP_CLOSED), speed=40)
        arm(op="move", q=to_cmd(q_l, GRIP_CLOSED), speed=8)
        img3, _ = arm.frame(); cv2.imwrite(TMP + "lifted.png", img3); print("photo:", TMP + "lifted.png")
        import time; time.sleep(4)                                       # hold up so it can be seen
        arm(op="move", q=to_cmd(q_l, GRIP_OPEN), speed=40)
    finally:
        if arm:
            arm.quit()


if __name__ == "__main__":
    main()
