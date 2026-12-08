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

HOST = "dwijen@dwijen.local"
TMP = "/private/tmp/claude-501/s/947012514449/scratchpad/run/"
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
GRIP_OPEN, GRIP_CLOSED = 70.0, 2.0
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
        subprocess.run(["scp", "-q", f"{HOST}:/tmp/srv.png", f"{HOST}:/tmp/srv_d.npy", TMP], check=True)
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


def solve_axes(target, q_from, finger, pos_tol=0.004, axis_tol=0.2):
    up = np.array([0, 0, 1.0]); opening = up - (up @ finger) * finger; opening /= np.linalg.norm(opening)
    r = ik.solve(target, q_from, finger=finger, opening=opening)
    if r.pos_err > pos_tol or r.axis_err > axis_tol or np.any(np.abs(np.degrees(r.q - DQ)) > LIM):
        raise RuntimeError(f"side approach: no IK for {np.round(target, 3)} (err {r.pos_err*1000:.1f} mm, axis {r.axis_err:.2f} rad)")
    return r.q


def plan_flat(det, dep, q0, a, shift=np.zeros(3)):
    """Fingers level (as flat as reachable), fixed jaw under the overhang, moving jaw on top.
    Uses platform.json (platform_calib.py, no-cloth photo): slide sideways from outside the cloth edge
    until the jaw tip is a.margin outside the platform edge, close, lift straight up."""
    plat = json.load(open(os.path.join(HERE, "platform.json")))
    here = lambda b: Rc.T @ (_RL @ np.array(b) + _tL - tc)            # left-arm frame -> this arm's frame
    E = [(int(u), int(v), here(b)) for u, v, *b in plat[ARM]]
    xy = np.array([b[:2] for _, _, b in E]); xy0 = xy - xy.mean(0)
    along = np.r_[np.linalg.svd(xy0)[2][0], 0]
    out = np.array([-along[1], along[0], 0])
    cen = np.mean([here(p[2:])[:2] for p in plat["right" if ARM == "left" else "left"]], 0)
    if (xy.mean(0) - cen) @ out[:2] < 0:
        out = -out                                                      # away from the platform
    v5 = det["tags"][NEAR_TAG]["px"][1]; mask = det["mask"]
    cands = []
    for u, v, b in sorted(E, key=lambda e: abs(e[1] - v5))[::2]:
        us = np.nonzero(mask[v])[0]
        if not len(us):
            continue
        c = ray_plane(us[0] if ARM == "left" else us[-1], v, b[2] + 0.002)
        over = (c - b) @ out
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
        pts = [("pre", st + [0, 0, 0.05]), ("low", st)]
        pts += [(f"slide{k}", st + (tip - st) * k / a.steps) for k in range(1, a.steps + 1)]
        return [(n, t + shift) for n, t in pts]
    def finger_at(t, tilt):
        rad = t.copy(); rad[2] = 0; rad /= np.linalg.norm(rad)
        return rad * np.cos(np.radians(tilt)) - np.array([0, 0, np.sin(np.radians(tilt))])
    for tilt in range(int(a.tilt), 46, 5):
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
                    q = solve_axes(top + [0, 0, a.lift * k / n], q, f, 0.004, 0.06); qs.append((f"lift{k}", q))
                except RuntimeError:
                    print(f"lift stops at {100 * a.lift * (k - 1) / n:.0f} cm"); break
            if not qs[-1][0].startswith("lift"):
                continue
            print(f"pinch at platform edge {np.round(b, 3)} (r {np.hypot(*b[:2]):.3f}), overhang {over*100:.1f} cm, "
                  f"fingers tilted {tilt} deg, jaw tip {a.margin*100:.1f} cm outside the platform edge")
            return qs
    raise RuntimeError(f"no reachable pinch along the {ARM} edge")


def fwd_dir():
    """Toward the sewing machine (along the platform's left edge, away from the camera), in this arm's frame."""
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
