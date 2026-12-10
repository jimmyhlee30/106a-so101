"""Right arm walks to the taught pedal points (camera/paddle_point.json, relative to machine tag 9).
Torque on where the arm is -> home (folded rest) -> side -> pedal -> hold -> pedal -> side -> home
-> torque off. Targets come from the live tag 9 pose + the saved offsets, so they survive arm/camera recalibration.

    sim/.venv/bin/python -u camera/pedal_walk.py --dry      # plan only (live frame + torque-off joint read), no motion
    sim/.venv/bin/python -u camera/pedal_walk.py            # real run
"""
import argparse, ast, importlib.util, json, os, subprocess, sys, time
import numpy as np, cv2
from scipy.spatial.transform import Rotation as R

os.environ["ARM"] = "right"
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("pinch_right", os.path.join(HERE, "pinch_left.py"))
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
P = json.load(open(os.path.join(HERE, "paddle_point.json")))
HOME = {"shoulder_pan": 1.3, "shoulder_lift": -100.9, "elbow_flex": 96.0, "wrist_flex": -96.9, "wrist_roll": -1.2}   # right folded rest (motor calib 2026-12-09)
DET = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_25h9))


def tag9(img, dep):
    c, ids, _ = DET.detectMarkers(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    if ids is None or P["tag"] not in ids.ravel():
        raise RuntimeError("machine tag 9 not visible: not moving")
    cr = c[list(ids.ravel()).index(P["tag"])].reshape(4, 2); s = P["tag_size_m"]
    obj = np.array([[-s/2, s/2, 0], [s/2, s/2, 0], [s/2, -s/2, 0], [-s/2, -s/2, 0]])
    K = np.array([[m.FX, 0, m.CX], [0, m.FY, m.CY], [0, 0, 1.]])
    _, rv, _ = cv2.solvePnP(obj, cr, K, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    return R.from_rotvec(rv.ravel()).as_matrix(), m.cam_pt(dep, *cr.mean(0))


def local_ik(target, q, finger=None, iters=40, w=0.05):
    """Small damped steps of pan/lift/elbow/wrist_flex from q until the grasp centre is on target (and the fingers
    point along `finger`, weighted w m/rad). Local only: never jumps to the other elbow branch (the multi-start IK did)."""
    q = q.copy()
    def res(q):
        T = m.ik.fk(q); r = target - T[:3, 3]
        return r if finger is None else np.r_[r, w * (finger - T[:3, 0])]
    for _ in range(iters):
        e = res(q)
        if np.linalg.norm(e) < 0.0003:
            break
        J = np.zeros((len(e), 4))
        for k in range(4):
            dq = np.zeros_like(q); dq[k] = 1e-4
            J[:, k] = -(res(q + dq) - e) / 1e-4
        q[:4] += np.linalg.solve(J.T @ J + 1e-6 * np.eye(4), J.T @ e)
    return q


PATH = []                                                                   # --path: pedal corrections (m) walked in order; back = reverse
RAW = {}                                                                    # targets before correction (adjust mode)


def plan(img, dep, names):
    Rt, tt = tag9(img, dep); q = m.to_urdf(HOME); out = []
    for n in names:
        if n == "centre":                                                   # pose 0: centre of the camera image, at
            ap = P["points"]["approach"]                                    # the approach point's height (user 2026-12-09:
            za = (m.Rc.T @ (tt + np.array(ap["p_minus_tag_camera_m"]) - m.tc))[2]   # come in from the side, not over the top)
            pb = m.ray_plane(m.CX, m.CY, za)
            q0 = m.to_urdf(ap["joints_deg_when_taught"]); q = local_ik(pb, q0)
            err = 1000 * np.linalg.norm(m.ik.fk(q)[:3, 3] - pb)
            print(f"  centre target {np.round(pb, 3)}  joints {np.round(np.degrees(q - m.DQ), 1)}  error {err:.0f} mm", flush=True)
            out.append((n, q, ap["gripper_pct"])); continue
        pt = P["points"][n]
        # target = live tag 9 POSITION + the taught offset (camera frame). The tag's rotation is not used: the tag is
        # small (~33 px) and its angle noise x 18 cm moved the target ~1 cm. (Camera moved/rotated -> re-teach.)
        if "p_minus_tag_base_m" in pt:                                       # user 2026-12-10: camera turned 15 deg ->
            pb = m.Rc.T @ (tt - m.tc) + np.array(pt["p_minus_tag_base_m"])   # offset kept in the arm frame, not camera
        else:
            pb = m.Rc.T @ (tt + np.array(pt["p_minus_tag_camera_m"]) - m.tc)    # target, right-arm base frame
        RAW[n] = pb.copy()
        pb = pb + np.array(pt.get("correction_m", [0, 0, 0]))               # hand-measured fix (loose joints / sag)
        q0 = m.to_urdf(pt["joints_deg_when_taught"])                         # Jimmy's taught arm shape
        if n == "pedal" and PATH:                                            # user 2026-12-09: e.g. left 3, then up 5,
            for i, c in enumerate(PATH):                                     # then left 2; the way back is the reverse
                tgt = RAW[n] + np.array(c); q0 = step_ik(tgt, q0, iters=300, max_total=np.radians(60))
                nm = n if i == len(PATH) - 1 else f"via{i + 1}"
                print(f"  {nm:6s} corr {np.round(100 * np.array(c), 1)} cm  target {np.round(tgt, 3)}  joints "
                      f"{np.round(np.degrees(q0 - m.DQ), 1)}  error {1000 * np.linalg.norm(m.ik.fk(q0)[:3, 3] - tgt):.0f} mm", flush=True)
                out.append((nm, q0.copy(), pt["gripper_pct"]))
            P["points"][n]["correction_m"] = list(PATH[-1]); continue
        q = step_ik(pb, q0, iters=200, max_total=np.radians(40))             # nudge it to the live target, same shape
        err = 1000 * np.linalg.norm(m.ik.fk(q)[:3, 3] - pb)
        print(f"  {n:6s} target {np.round(pb, 3)}  joints {np.round(np.degrees(q - m.DQ), 1)}  (taught "
              f"{np.round(np.degrees(q0 - m.DQ), 1)})  error {err:.0f} mm", flush=True)
        out.append((n, q, pt["gripper_pct"]))
    return out


def step_ik(target, q, iters=60, max_step=np.radians(1.0), max_total=np.radians(12.0)):
    """Adjust-mode IK: tiny capped steps from the current pose; never more than 12 deg per joint per command,
    so an out-of-reach target just goes as close as it can instead of flipping."""
    q0 = q.copy(); q = q.copy()
    for _ in range(iters):
        e = target - m.ik.fk(q)[:3, 3]
        if np.linalg.norm(e) < 0.0003:
            break
        J = np.zeros((3, 4))
        for k in range(4):
            dq = np.zeros_like(q); dq[k] = 1e-4
            J[:, k] = (m.ik.fk(q + dq)[:3, 3] - m.ik.fk(q)[:3, 3]) / 1e-4
        d = np.linalg.solve(J.T @ J + 1e-4 * np.eye(4), J.T @ e)
        d *= min(1.0, max_step / (np.abs(d).max() + 1e-12))
        q[:4] = q0[:4] + np.clip(q[:4] + d - q0[:4], -max_total, max_total)
    return q


def adjust(r, steps, a):
    """Wait at the step before the last one; each command moves the last point's correction and re-does
    (before -> last). Commands (cm, right-arm base: fwd = x, left = y, up = z): 'up 1', 'down 0.5', 'fwd 1', 'rev 1',
    'left 1', 'right 1', 'again', 'save' (write correction_m to paddle_point.json), 'done' (go home)."""
    n, q_last, g = steps[-1]; pn, q_pre, g_pre = steps[-2]
    corr = np.array(P["points"][n].get("correction_m", [0.0, 0.0, 0.0]), float)
    cmdf = m.TMP + "pedal_cmd"
    if os.path.exists(cmdf):
        os.remove(cmdf)
    D = {"up": (2, 1), "down": (2, -1), "fwd": (0, 1), "rev": (0, -1), "left": (1, 1), "right": (1, -1)}
    print(f"ADJUST at {n}: correction {np.round(100 * corr, 1)} cm. Waiting for commands in {cmdf}", flush=True)
    while True:
        if not os.path.exists(cmdf):
            time.sleep(0.2); continue
        time.sleep(0.1); c = open(cmdf).read().split(); os.remove(cmdf)
        if not c:
            continue
        if c[0] == "done":
            break
        if c[0] == "save":
            F = json.load(open(os.path.join(HERE, "paddle_point.json"))); F["points"][n]["correction_m"] = corr.tolist()
            json.dump(F, open(os.path.join(HERE, "paddle_point.json"), "w"), indent=1); P["points"][n]["correction_m"] = corr.tolist()
            print(f"SAVED correction {np.round(100 * corr, 1)} cm", flush=True); continue
        if c[0] in D:
            k, sgn = D[c[0]]; corr[k] += sgn * float(c[1]) / 100
        elif c[0] != "again":
            print("commands: up/down/fwd/rev/left/right <cm>, again, save, done", flush=True); continue
        q_last = step_ik(RAW[n] + corr, q_last)
        miss = 1000 * np.linalg.norm(m.ik.fk(q_last)[:3, 3] - (RAW[n] + corr))
        got = r(op="move", q=m.to_cmd(q_last, g), speed=a.speed)["q"]
        print(f"AT {n}: correction {np.round(100 * corr, 1)} cm (not saved){'  OUT OF REACH by %.0f mm' % miss if miss > 3 else ''}"
              f"  reached {[round(got[j], 1) for j in m.J[:4]]}. Next command?", flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry", action="store_true")
    ap.add_argument("--points", default="centre,approach,pedal"); ap.add_argument("--hold", type=float, default=3.0)
    ap.add_argument("--speed", type=float, default=15.0)
    ap.add_argument("--stay", action="store_true", help="adjust mode: after the pedal wait at pose 1 for commands in TMP/pedal_cmd")
    ap.add_argument("--nohome", action="store_true", help="skip the first trip home; plan from where the arm is")
    ap.add_argument("--path", default=None, help="pedal corrections in cm walked in order, e.g. '0,3,0;0,3,5;0,5,5'")
    ap.add_argument("--retract-first", action="store_true", help="arm starts at the pedal: first go back the path to pose 1")
    ap.add_argument("--press", default=None, help="at the pedal, step ONLY the gripper to these %% (gentle: small steps, all > 5 so no squeeze), e.g. '16,13,10,7'")
    ap.add_argument("--flip", action="store_true", help="roll the wrist 180 at pose 1 so the moving jaw is on top")
    ap.add_argument("--flipped-now", action="store_true", help="the arm is already wrist-flipped (retract flipped)")
    ap.add_argument("--retract-path", default=None, help="path (same format as --path) the arm is on now; back out along it")
    ap.add_argument("--back-home", action="store_true", help="with --retract-first: back out, go home, torque off, stop")
    ap.add_argument("--corr", default=None, help="start pedal correction in cm 'fwd,left,up' (not saved)")
    a = ap.parse_args(); names = a.points.split(",")
    if a.path: PATH[:] = [[float(v) / 100 for v in p.split(",")] for p in a.path.split(";")]
    if a.corr: P["points"]["pedal"]["correction_m"] = [float(v) / 100 for v in a.corr.split(",")]
    if a.dry:
        subprocess.run(["ssh", m.HOST, "cd ~/sewing/camera && cp /tmp/sewing_latest_color.png /tmp/srv.png && .venv/bin/python -c "
                        "\"import numpy as np; np.save('/tmp/srv_d.npy', np.load('/tmp/sewing_latest_depth.npy').astype(np.float32))\""], check=True)
        subprocess.run(["scp", "-q", f"{m.HOST}:/tmp/srv.png", f"{m.HOST}:/tmp/srv_d.npy", m.TMP], check=True)
        plan(cv2.imread(m.TMP + "srv.png"), np.load(m.TMP + "srv_d.npy"), names)
        return
    r = m.Remote()
    try:
        print("torque on", flush=True)
        g0 = r(op="read")["q"]["gripper"]; home = m.to_urdf(HOME)
        if not a.nohome:
            print("-> home", flush=True); r(op="move", q=m.to_cmd(home, g0), speed=a.speed)
        img, dep = r.frame(); steps = plan(img, dep, names)          # look at tag 9 from home: arm folded, tag not covered
        back = steps
        if a.retract_path:                                                   # back out along the path the arm came in on
            keep = list(PATH); PATH[:] = [[float(v) / 100 for v in p.split(",")] for p in a.retract_path.split(";")]
            back = plan(img, dep, names); PATH[:] = keep
        if a.flipped_now:
            m.ROLL_FLIP = True                                               # arm is already flipped: back out flipped
        if a.retract_first:
            for n, q, g in reversed(back[:-1]):
                print(f"-> back to {n}", flush=True); r(op="move", q=m.to_cmd(q, g), speed=a.speed)
        if a.back_home:                                                      # only back out and go home, torque off
            r(op="move", q=m.to_cmd(home, g0 if a.nohome else steps[0][2]), speed=a.speed)
            print("-> home", flush=True)
            r.p.stdin.write(json.dumps({"op": "quit", "home": False}) + "\n"); r.p.stdin.flush()
            r.p.wait(timeout=20); print("home, torque off", flush=True); return
        m.ROLL_FLIP = a.flip                                                 # applied from pose 1 on (first forward step)
        for n, q, g in steps:
            print(f"-> {n}", flush=True); got = r(op="move", q=m.to_cmd(q, g), speed=a.speed)["q"]; cmd = m.to_cmd(q, g)
            print(f"   {n}: asked {[round(cmd[j], 1) for j in m.J[:4]]}  reached {[round(got[j], 1) for j in m.J[:4]]}  "
                  f"tip off by {1000 * np.linalg.norm(m.ik.fk(m.to_urdf(got))[:3, 3] - m.ik.fk(q)[:3, 3]):.0f} mm", flush=True)
        print(f"at {steps[-1][0]}: holding {a.hold:.0f} s", flush=True); time.sleep(a.hold)
        if a.press:                                                          # user 2026-12-09: arm too weak to push the
            nq = steps[-1][1]                                                # pedal; close only the top jaw, gently
            for gp in [float(v) for v in a.press.split(",")]:
                got = r(op="move", q=m.to_cmd(nq, max(gp, 6.0)), speed=a.speed)["q"]
                print(f"   gripper asked {max(gp, 6.0):.1f}%  reached {got['gripper']:.1f}%", flush=True)
        if a.stay:
            adjust(r, steps, a)
        for n, q, g in reversed(steps[:-1]):
            print(f"-> back to {n}", flush=True); r(op="move", q=m.to_cmd(q, g), speed=a.speed)
        print("-> home", flush=True); r(op="move", q=m.to_cmd(home, g0), speed=a.speed)
        r.p.stdin.write(json.dumps({"op": "quit", "home": False}) + "\n"); r.p.stdin.flush()   # torque off at home
        r.p.wait(timeout=20); print("home, torque off", flush=True)
    except BaseException:
        r.quit(); raise                                    # error / Ctrl-C: server returns to its start pose, torque off


if __name__ == "__main__":
    main()
