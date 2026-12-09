"""An arm (--arm left|right) pinches the cloth's edge on its side. Left: edge beside tag 5, lifts 5 cm, goes home, torque off.
Runs on the Mac (needs placo from sim/.venv); drives the arm through guarded_server.py over ssh
(speed-capped, stall detection; copy it to ~/jimmy-so101 on the Jetson). --up 0.05 runs the same
path 5 cm above the cloth, as a first test. The claw comes in level, so the
cloth's edge must overhang its support. After sliding under, it waits: the claw closes only when
you confirm the bottom claw is touching the cloth.

    sim/.venv/bin/python camera/pinch_left.py [--dry] [--lift 0.05]

Steps: open gripper, lift high -> across to above the start point -> down beside the edge ->
slide under -> wait for you -> close -> lift -> release -> back the way it came.
"""
import argparse, json, os, subprocess, sys
import numpy as np, cv2
from scipy.spatial.transform import Rotation as Rot

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "sim")]
import cloth_markers
from guarded_server import approach_points, level_slide_points, wait_for_contact
import place
from ik import ArmIK

HOST = os.environ.get("JETSON", "dwijen@dwijen")   # Tailscale name: works from any network; JETSON=user@host to override
TMP = os.path.join(os.environ.get("TMPDIR", "/tmp"), "pinch_left_run") + "/"
J = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
# which arm: decided before anything else, as the calibration below depends on it
_pre = argparse.ArgumentParser(add_help=False)
_pre.add_argument("--arm", choices=["left", "right"], default="left")
ARM = _pre.parse_known_args()[0].arm
LIM = np.array([100, 95, 95, 95 if ARM == "left" else 85, 150])   # right wrist_flex motor range is smaller
TAG_EDGE, TAG_OTHER = (5, 7) if ARM == "left" else (7, 5)    # cloth tag beside this arm's edge, and across
CALIB = os.environ.get("CALIB", os.path.join(HERE, "arm_left_calib.json") if ARM == "left"   # CALIB=path
                       else os.path.join(HERE, "arm_right_calib_new.json"))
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
               f"--arm {ARM} --max-speed {max_speed:g}")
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


# How far the fixed (lower) jaw reaches below the grasp centre at each downward tilt (deg: m), from its
# 3D model. From 25 deg up its TIP is the lowest part; flatter, its thick back would hit the table first.
CLAW_DROP = {25: 0.013, 30: 0.013, 35: 0.013, 40: 0.012, 45: 0.012, 50: 0.011, 55: 0.010, 60: 0.010}
SKIM = 0.001            # lower jaw tip this far below the cloth surface, so it passes under it
# Level slide (the default): the cloth's edge must OVERHANG its support. The lower jaw's top face is
# 8 mm under the grasp centre (3D model), so a grasp centre at the cloth's top surface takes that face
# just below an edge up to ~8 mm thick; then "u" raises it until it touches.
LEVEL_TILTS = (0, 5, 10, 15, 20)
LEVEL_JAW_Z = 0.0


def plan_side(det, dep, q0, a):
    """Waypoints: down beside this arm's edge of the cloth, slide the lower jaw under it until the grasp
    point is at the pinch point (top jaw over it, bottom jaw under it). Fixed jaw is on the grasp frame's
    -y side, so opening (+y) = up puts it underneath. Without --tilt, as level as the arm can reach
    (0..20 deg); --tilt 25 or more is the angled style for cloth lying flat on a surface."""
    if a.tilt is not None:
        return _plan_at(det, dep, q0, a, a.tilt)
    for tilt in LEVEL_TILTS:
        try:
            return _plan_at(det, dep, q0, a, tilt)
        except RuntimeError as e:
            if "no IK" not in str(e):
                raise
            last = e
    raise RuntimeError("cannot reach with the claw level. Raise the cloth (edge about 10 cm above the table) or "
                       f"move the pinch point farther from the arm's base, about 30-35 cm. ({last})")


def _plan_at(det, dep, q0, a, tilt_deg):
    tags = det["tags"]; p = det["pinch"][ARM]
    z_cloth = float((Rc.T @ (cam_pt(dep, *tags[TAG_EDGE]["px"]) - tc))[2])
    edge = ray_plane(*p["edge_px"], z_cloth)
    inner = ray_plane(*tags[TAG_OTHER]["px"], z_cloth)
    out = edge - inner; out[2] = 0; out /= np.linalg.norm(out)        # horizontal, pointing off the cloth
    pinch = ray_plane(*p["pinch_px"], z_cloth)                       # a little in from the edge
    # a 5-joint arm can only point its fingers radially (in the vertical plane through the pan
    # axis), so slide outward from the base; the edge faces partly toward the base, so the
    # start point (base side) is off the cloth and the slide crosses under the edge.
    rad = pinch.copy(); rad[2] = 0; rad /= np.linalg.norm(rad)
    if rad @ out > -0.15:
        raise RuntimeError(f"{ARM} edge doesn't face the arm (outward . radial = {rad @ out:.2f})")
    tilt = np.radians(tilt_deg)
    finger = rad * np.cos(tilt) + np.array([0, 0, -np.sin(tilt)])
    level = tilt_deg < min(CLAW_DROP)
    near = min(CLAW_DROP, key=lambda t: abs(t - tilt_deg))
    zg = z_cloth + (a.jaw_z if a.jaw_z is not None else LEVEL_JAW_Z if level else CLAW_DROP[near] - SKIM)
    up = np.array([0, 0, a.up])
    cross = 1.0 / max(-(rad @ out), 0.3)                              # slant: path length per cm of depth
    inset = float(np.linalg.norm((pinch - edge)[:2]))
    under = inset * cross                                             # path from the edge to the pinch point
    edge = pinch - rad * under                                        # where the slide line meets the edge
    back = a.back
    if level:
        pts = [(name, np.array(t)) for name, t in level_slide_points(edge, rad, zg, under, back)]
    else:
        pts = [("start", edge - rad * back + finger * -0.03), ("low", edge - rad * back + [0, 0, zg - edge[2]])]
        for k in range(1, 6):
            pts.append((f"slide{k}", edge + rad * (-back + k * (back + under) / 5) + [0, 0, zg - edge[2]]))
    pts = [(name, t + up) for name, t in pts]
    qs, q = [], q0
    for name, t in pts:
        q = solve_axes(t, q, finger); qs.append((name, q))
    lift = pts[-1][1] + [0, 0, a.lift]
    qs.append(("lift", solve_axes(lift, q, finger)))
    print(f"tilt {tilt_deg:g} deg; pinch point {100 * np.hypot(*pinch[:2]):.0f} cm from the base, "
          f"{1000 * inset:.0f} mm in from the edge; grasp height {1000 * (zg - z_cloth):.0f} mm above the cloth")
    print(f"edge base {np.round(edge, 3)}, cloth z {z_cloth:.3f}, outward {np.round(out, 2)}, slide dir {np.round(rad, 2)}, slant x{cross:.1f}")
    return qs


SWING_MIN_CROSS = 0.5   # at least this much of a base turn's motion must go into the edge, not along it


def turn_further(pinch, outward, inset, deeper):
    """The pinch point `deeper` metres further in from the edge, reached by continuing the base turn: the
    same distance from the base, so it asks no more reach. Returns (new pinch point, new inset)."""
    r = float(np.hypot(pinch[0], pinch[1])); az = float(np.arctan2(pinch[1], pinch[0]))
    into = float(np.array([-np.sin(az), np.cos(az)]) @ outward[:2])   # how much a turn crosses the edge
    if abs(into) < SWING_MIN_CROSS:
        raise RuntimeError(f"a base turn would run along this edge, not into it ({abs(into):.2f}): use --slide")
    az -= np.sign(into) * deeper / abs(into) / r
    return np.array([r * np.cos(az), r * np.sin(az), pinch[2]]), inset + deeper


def swing_points(pinch, outward, inset, z_grasp, back, above):
    """Waypoints for a base-turn pickup: come down beside the edge, then move along an arc about the base,
    sideways under the edge, to the pinch point. `outward` is the horizontal unit direction off the cloth at
    that edge, `inset` how far the pinch point is inside the edge. Returns [(name, point, finger heading)]."""
    r = float(np.hypot(pinch[0], pinch[1])); az = float(np.arctan2(pinch[1], pinch[0]))
    rad = np.array([np.cos(az), np.sin(az)]); turn = np.array([-rad[1], rad[0]])      # radial; counter-clockwise
    cross = abs(float(turn @ outward[:2]))
    if cross < SWING_MIN_CROSS:
        raise RuntimeError(f"a base turn would run along this edge, not into it ({cross:.2f}): use --slide")
    if rad @ outward[:2] > 0.1:
        raise RuntimeError("the claw would point off the cloth, putting its thick back under it")
    arc = (inset + back) / cross
    start = az + np.sign(turn @ outward[:2]) * arc / r

    def at(angle, z):
        return np.array([r * np.cos(angle), r * np.sin(angle), z]), np.array([np.cos(angle), np.sin(angle), 0.0])

    out = [("start", *at(start, z_grasp + above))]
    steps = max(3, int(np.ceil(above / 0.025)))                         # straight down, at most 2.5 cm a step
    out += [(f"down{k}", *at(start, z_grasp + above * (1 - k / steps))) for k in range(1, steps + 1)]
    out += [(f"swing{k}", *at(start + (az - start) * k / 5, z_grasp)) for k in range(1, 6)]
    return out


def plan_swing(det, dep, q0, a, tilt_deg, above=0.05):
    """Like plan_side, but the claw (level, or tilt_deg down) comes in by turning about the base."""
    tags = det["tags"]; p = det["pinch"][ARM]
    z_cloth = float((Rc.T @ (cam_pt(dep, *tags[TAG_EDGE]["px"]) - tc))[2])
    edge = ray_plane(*p["edge_px"], z_cloth)
    out = edge - ray_plane(*tags[TAG_OTHER]["px"], z_cloth); out[2] = 0; out /= np.linalg.norm(out)
    pinch = ray_plane(*p["pinch_px"], z_cloth)
    inset = float(np.linalg.norm((pinch - edge)[:2]))
    if getattr(a, "pull", 0):                          # grip this much nearer the base (claw tip off things)
        rad = np.array([pinch[0], pinch[1], 0.0]) / np.hypot(pinch[0], pinch[1])
        pinch = pinch - a.pull * rad
        inset = inset + a.pull * float(rad @ out)      # still measured from the same edge
        if inset < 0.007:
            raise RuntimeError("pulling the grip point back leaves too little cloth in the claw")
    if getattr(a, "along", 0):                         # grip this far along the edge, away from the arm's base
        run = np.array([-out[1], out[0], 0.0])
        rad = np.array([pinch[0], pinch[1], 0.0]) / np.hypot(pinch[0], pinch[1])
        pinch = pinch + a.along * np.sign(run @ rad) * run
    zg = z_cloth + (a.jaw_z if a.jaw_z is not None else LEVEL_JAW_Z) + a.up
    if getattr(a, "deeper", 0):                        # turn further about the base: more cloth in the claw
        pinch, inset = turn_further(pinch, out, inset, a.deeper)
    t = np.radians(tilt_deg)
    qs, q = [], q0
    for name, point, heading in swing_points(pinch, out, inset, zg, a.back, above):
        finger = heading * np.cos(t) + np.array([0, 0, -np.sin(t)])
        q = solve_axes(point, q, finger); qs.append((name, q))
    for high in (a.lift, a.lift + 0.016):              # the lift, also after raising for contact
        q_lift = solve_axes(point + [0, 0, high], q, finger)
        if high == a.lift:
            qs.append(("lift", q_lift))
    return qs


HIGH = (0.12, 0.10, 0.08)      # m above the grasp height of the start point: travel height, best first


def plan_approach(q0, q_start):
    """Lift first, then travel across, then come down to the start point. Claw angle is left free here
    (only a lean towards level), the position is what matters. Raises before anything moves."""
    now, start = ik.fk(q0)[:3, 3].copy(), ik.fk(q_start)[:3, 3].copy()
    flat = np.array([start[0], start[1], 0.0]) / np.linalg.norm(start[:2])
    for high in HIGH:
        qs, q, why = [], q0, None
        for name, t in approach_points(now, start, start[2] - 0.05 + high):
            r = ik.solve(np.array(t), q, prefer_finger=flat)
            if r.pos_err > 0.004 or np.any(np.abs(np.degrees(r.q - DQ)) > LIM):
                why = f"{name} is out of reach"
            elif np.abs(np.degrees(r.q - q)).max() > 60:
                why = f"{name} would need a {np.abs(np.degrees(r.q - q)).max():.0f} deg jump"
            if why:
                break
            q = r.q
            qs.append((name, q))
        if not why:
            return qs
    raise RuntimeError(f"no safe way up and over from here ({why}). Rest the arm a bit more open and "
                       "away from its base, then rerun.")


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
    ap.add_argument("--jaw-z", type=float, default=None,
                    help="side: grasp centre height above cloth (default: from the claw's shape)")
    ap.add_argument("--tilt", type=float, default=None,
                    help="side: fingers tilted down, deg (default: as level as reachable, 0..20)")
    ap.add_argument("--back", type=float, default=0.03, help="side: start this far before the edge (m)")
    ap.add_argument("--arm", choices=["left", "right"], default="left")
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
        q0 = to_urdf(place.read_arms((ARM,))[ARM]["q"]); arm = None
        if ARM == "right" and not C.get("wrist_measured") and not a.dry:
            raise SystemExit("the right arm's wrist offsets are not measured yet: dry run only")
    try:
        det = cloth_markers.detect(img, dep, FX)
        if not a.top:
            plan = plan_side(det, dep, q0, a)
            approach = plan_approach(q0, plan[0][1])
            for name, q in approach + plan:
                print(f"  {name:7s}", np.round(np.degrees(q - DQ), 1), "pos", np.round(ik.fk(q)[:3, 3], 3))
            if a.dry:
                return
            if (a.tilt is None or a.tilt < min(CLAW_DROP)) and not a.up and input(
                    "Is there EMPTY SPACE under this edge of the cloth, at least 3 cm in and 4 cm down? "
                    "type yes: ").strip().lower() != "yes":
                raise SystemExit("not moving: let the edge overhang its support first")
            import time
            arm = Remote(a.speed); t0 = time.time()
            for name, q in approach:                                                     # 1) up and over, jaws open
                arm(op="move", q=to_cmd(q, GRIP_OPEN), speed=25)
            for name, q in plan[:-1]:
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
