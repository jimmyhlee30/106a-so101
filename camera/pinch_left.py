"""Left arm pinches the cloth's left edge (beside tag 5), lifts 5 cm, goes home, torque off.
Runs on the Mac (needs placo from sim/.venv); drives the arm through guarded_server.py over ssh
(speed-capped, stall detection; copy it to ~/jimmy-so101 on the Jetson). --up 0.05 runs the same
path 5 cm above the cloth, as a first test. After sliding under, it waits: the claw closes only when
you confirm the bottom claw is touching the cloth.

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
from guarded_server import wait_for_contact
from ik import ArmIK

HOST = os.environ.get("JETSON", "dwijen@dwijen")   # Tailscale name: works from any network; JETSON=user@host to override
TMP = os.path.join(os.environ.get("TMPDIR", "/tmp"), "pinch_left_run") + "/"
J = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
LIM = np.array([100, 95, 95, 95, 150])
CALIB = os.environ.get("CALIB", os.path.join(HERE, "arm_left_calib.json"))   # CALIB=path to try another fit
C = json.load(open(CALIB))
print("calibration:", CALIB, flush=True)
Rc, tc = Rot.from_rotvec(C["R_cam_base_rotvec"]).as_matrix(), np.array(C["t_cam_base"])
DQ, OFF = np.array(C["dq_rad"]), np.array(C["tag_off_m"])
FX, FY, CX, CY = C["fx"], C["fy"], C["cx"], C["cy"]
GRIP_OPEN, GRIP_CLOSED = 100.0, 2.0   # 100 here is only about 60 % of the real opening (motor calibration differs)
ik = ArmIK()


class Remote:
    def __init__(self, max_speed):
        cmd = ("cd ~/jimmy-so101 && PYTHONDONTWRITEBYTECODE=1 ~/lerobot-env/bin/python -u guarded_server.py "
               f"--max-speed {max_speed:g}")
        # own session: Ctrl-C must not kill ssh before the server has backed out and reported
        self.p = subprocess.Popen(["ssh", HOST, cmd], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  text=True, start_new_session=True)
        self.first = self._get()
        if "error" in self.first:
            raise RuntimeError(f"arm server: {self.first['error']}")

    def _get(self):
        for line in self.p.stdout:
            if line.startswith("{"):
                return json.loads(line)
        raise RuntimeError("arm server ended")

    def __call__(self, **c):
        self.p.stdin.write(json.dumps(c) + "\n"); self.p.stdin.flush()
        r = self._get()
        if "error" in r:
            self.ended = r
            raise RuntimeError(f"arm stopped: {r['error']} (back at start: {r.get('at_start')}, torque off)")
        return r

    def frame(self):
        self(op="frame")
        subprocess.run(["scp", "-q", f"{HOST}:/tmp/srv.png", f"{HOST}:/tmp/srv_d.npy", TMP], check=True)
        return cv2.imread(TMP + "srv.png"), np.load(TMP + "srv_d.npy")

    ended = None

    def quit(self):
        if self.ended:
            return
        try:
            self.p.stdin.write(json.dumps({"op": "quit"}) + "\n"); self.p.stdin.flush()
            r = self._get()
            while "done" not in r:                      # a reply to an interrupted command may come first
                r = self._get()
            print(r)
        except Exception as e:
            print("quit:", e)


def cam_pt(dep, u, v, r=4):
    w = dep[int(v) - r:int(v) + r + 1, int(u) - r:int(u) + r + 1]; w = w[w > 0]
    z = float(np.median(w)); return np.array([(u - CX) / FX * z, (v - CY) / FY * z, z])


def to_urdf(qd): return np.radians([qd[j] for j in J]) + DQ
def to_cmd(q, grip): return {**{j: float(a) for j, a in zip(J, np.degrees(q - DQ))}, "gripper": grip}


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


def solve_axes(target, q_from, finger):
    up = np.array([0, 0, 1.0]); opening = up - (up @ finger) * finger; opening /= np.linalg.norm(opening)
    r = ik.solve(target, q_from, finger=finger, opening=opening)
    if r.pos_err > 0.004 or r.axis_err > 0.12 or np.any(np.abs(np.degrees(r.q - DQ)) > LIM):
        raise RuntimeError(f"side approach: no IK for {np.round(target, 3)} (err {r.pos_err*1000:.1f} mm, axis {r.axis_err:.2f} rad)")
    return r.q


def plan_side(det, dep, q0, a):
    """Waypoints to slide the fixed (lower) jaw under the cloth's left edge from the side.
    Fixed jaw is on the grasp frame's -y side, so opening (+y) = up puts it underneath."""
    tags = det["tags"]; p = det["pinch"]["left"]
    z_cloth = float((Rc.T @ (cam_pt(dep, *tags[5]["px"]) - tc))[2])
    edge = ray_plane(*p["edge_px"], z_cloth)
    inner = ray_plane(*tags[7]["px"], z_cloth)
    out = edge - inner; out[2] = 0; out /= np.linalg.norm(out)        # horizontal, pointing off the cloth
    # a 5-joint arm can only point its fingers radially (in the vertical plane through the pan
    # axis), so slide outward from the base; the edge faces partly toward the base, so the
    # start point (base side) is off the cloth and the slide crosses under the edge.
    rad = edge.copy(); rad[2] = 0; rad /= np.linalg.norm(rad)
    if rad @ out > -0.15:
        raise RuntimeError(f"left edge doesn't face the arm (outward . radial = {rad @ out:.2f})")
    tilt = np.radians(a.tilt)
    finger = rad * np.cos(tilt) + np.array([0, 0, -np.sin(tilt)])
    zg = z_cloth + a.jaw_z
    up = np.array([0, 0, a.up])
    cross = 1.0 / max(-(rad @ out), 0.3)                              # slant: path length per cm of depth
    back = a.back
    pts = [("start", edge - rad * back + finger * -0.03), ("low", edge - rad * back + [0, 0, zg - edge[2]])]
    for k in range(1, 6):
        pts.append((f"slide{k}", edge + rad * (-back + k * (back + a.under) / 5) + [0, 0, zg - edge[2]]))
    pts = [(name, t + up) for name, t in pts]
    print(f"edge base {np.round(edge, 3)}, cloth z {z_cloth:.3f}, outward {np.round(out, 2)}, slide dir {np.round(rad, 2)}, slant x{cross:.1f}")
    qs, q = [], q0
    for name, t in pts:
        q = solve_axes(t, q, finger); qs.append((name, q))
    lift = pts[-1][1] + [0, 0, a.lift]
    qs.append(("lift", solve_axes(lift, q, finger)))
    return qs


def tag4_error(img, dep, q):
    """Where the camera sees tag 4 minus where the calibration puts it, in the base frame (m)."""
    tags = cloth_markers.decode_tags(img)
    if 4 not in tags:
        return None
    for j, a in zip(J, q): ik.robot.set_joint(j, a)
    ik.robot.update_kinematics()
    T = ik.robot.get_T_world_frame("wrist_link")
    pred = Rc @ (T[:3, :3] @ OFF + T[:3, 3]) + tc
    return Rc.T @ (cam_pt(dep, *tags[4]) - pred)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry", action="store_true")
    ap.add_argument("--lift", type=float, default=0.05); ap.add_argument("--hover", type=float, default=0.05)
    ap.add_argument("--depth", type=float, default=0.008, help="grasp centre height above the cloth when closing")
    ap.add_argument("--top", action="store_true", help="old top-down pinch instead of the side slide")
    ap.add_argument("--jaw-z", type=float, default=0.004, help="side: grasp centre height above cloth surface")
    ap.add_argument("--under", type=float, default=0.025, help="side: how far the jaw slides under the edge")
    ap.add_argument("--tilt", type=float, default=10, help="side: fingers tilted down (deg)")
    ap.add_argument("--back", type=float, default=0.03, help="side: start this far before the edge (m)")
    ap.add_argument("--up", type=float, default=0.0, help="run the whole side path this much higher (m)")
    ap.add_argument("--speed", type=float, default=10, help="speed cap on the arm, deg/s (1..30)")
    a = ap.parse_args()
    if a.top and not a.dry:
        raise SystemExit("--top is plan-only now (use --dry)")
    if not 0 <= a.up <= 0.08:
        raise SystemExit("--up must be between 0 and 0.08 m")
    os.makedirs(TMP, exist_ok=True)
    if True:    # plan from the viewer's latest frame + a torque-off joint read
        subprocess.run(["ssh", HOST, "cd ~/sewing/camera && cp /tmp/sewing_latest_color.png /tmp/srv.png && "
                        ".venv/bin/python -c \"import numpy as np; np.save('/tmp/srv_d.npy', np.load('/tmp/sewing_latest_depth.npy').astype(np.float32))\""], check=True)
        subprocess.run(["scp", "-q", f"{HOST}:/tmp/srv.png", f"{HOST}:/tmp/srv_d.npy", TMP], check=True)
        img, dep = cv2.imread(TMP + "srv.png"), np.load(TMP + "srv_d.npy")
        out = subprocess.run(["ssh", HOST, "cd ~/sewing/camera && ~/lerobot-env/bin/python arm_io.py read 2>/dev/null | tail -1"],
                             capture_output=True, text=True).stdout
        import ast; q0 = to_urdf(ast.literal_eval(out)); arm = None
    try:
        det = cloth_markers.detect(img, dep, FX)
        if not a.top:
            plan = plan_side(det, dep, q0, a)
            for name, q in plan:
                print(f"  {name:7s}", np.round(np.degrees(q - DQ), 1), "pos", np.round(ik.fk(q)[:3, 3], 3))
            if a.dry:
                return
            import time
            arm = Remote(a.speed); t0 = time.time()
            arm(op="move", q=to_cmd(plan[0][1], GRIP_OPEN), speed=40)                    # 1) to the spot, jaws open
            for name, q in plan[1:-1]:
                arm(op="move", q=to_cmd(q, GRIP_OPEN), speed=25)                         # 2) down + slide under
            q_end = plan[-2][1]
            T = ik.fk(q_end); pos, finger = T[:3, 3].copy(), T[:3, 0].copy()
            at = {"q": q_end}

            def move_to_height(dz):
                try:
                    q = solve_axes(pos + [0, 0, dz], at["q"], finger)
                except RuntimeError as e:
                    raise ValueError(e)
                arm(op="move", q=to_cmd(q, GRIP_OPEN), speed=5)
                at["q"] = q

            dz = wait_for_contact(input, move_to_height)                                 # 3) confirm contact
            if dz is None:
                return
            arm(op="move", q=to_cmd(at["q"], GRIP_CLOSED), speed=60)                    # 4) close
            q_lift = solve_axes(pos + [0, 0, dz + a.lift], at["q"], finger)
            arm(op="move", q=to_cmd(q_lift, GRIP_CLOSED), speed=20)                     #    lift
            print(f"lifted after {time.time() - t0:.0f} s; holding 4 s", flush=True)
            time.sleep(4)
            arm(op="move", q=to_cmd(q_lift, GRIP_OPEN), speed=60)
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
