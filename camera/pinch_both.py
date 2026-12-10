"""Both arms, one program: right AND left pinch + small lift at the same time (threads), both rise together,
both move forward together toward the machine, hold until released.

    sim/.venv/bin/python -u camera/pinch_both.py [--up 0.105] [--fwd 0.30] [--small 0.04]
--fwd is a maximum: both arms go forward together until either one can't reach further.
While holding, nudge both grips without letting go:  echo "fwd 3" > <TMP>/cmd_both   (cm; also "up -2", "fwd -5")
Let go: touch <TMP>/release_both  (or Ctrl-C). Opens both grippers, backs off, arms go home, torque off.
Retries a missed grip up to --tries times (fresh camera look, 1 cm deeper each time).
--loop 1: connect once and stay connected. Enter (or touch <TMP>/go_both) = one full pinch run; while holding,
Enter = let go (or type 'fwd 3' + Enter); after letting go the arms go back to their start pose (torque stays on)
and it waits again. q + Enter or Ctrl-C = quit (arms home, torque off).
"""
import argparse, importlib.util, json, os, select, sys, termios, threading, time
FRAME_LOCK = threading.Lock()
SHOT = {}      # --loop: the one frame taken at the trigger, used for tag 9 and each arm's first look
PLAN_LOCK = threading.Lock()
START = threading.Barrier(2)
CLOSE = threading.Barrier(2)   # both grippers close at the same moment (one closing first drags the cloth)   # both arms plan first, then start moving at the same moment   # IK planners are not thread-safe: plan one at a time, move together      # both arm servers write the same /tmp/srv.png on the Jetson
from types import SimpleNamespace
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RIGHT_RELEASE_OPEN = float(os.environ.get("RIGHT_RELEASE_OPEN", 35))   # % open when the right arm lets go (70 = ~90 deg hit the machine)


def load(arm):
    os.environ["ARM"] = arm
    spec = importlib.util.spec_from_file_location(f"pinch_{arm}", os.path.join(HERE, "pinch_left.py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


class Side:
    def __init__(self, arm, margin, tilt, small):
        self.name, self.m = arm, load(arm)
        self.a = SimpleNamespace(margin=margin, jaw_z=-0.02, tilt=tilt, steps=2, outside=0.015, lift=small)
        self.r = None; self.q = None; self.plan = None

    def cmd(self, q, grip):
        return self.m.to_cmd(q, grip)

    def send(self, q, grip, speed):
        self.r.p.stdin.write(json.dumps({"op": "move", "q": self.cmd(q, grip), "speed": speed}) + "\n"); self.r.p.stdin.flush()

    def move(self, q, grip, speed):
        self.send(q, grip, speed); return self.r._get()

    def look(self):
        with FRAME_LOCK:
            img, dep = [x.copy() for x in SHOT.pop(self.name)] if self.name in SHOT else self.r.frame()
        q = self.m.to_urdf(self.r(op="read")["q"])
        return img, dep, q

    def pinch(self, tries):
        m, a, G = self.m, self.a, self.m
        waited = False
        for attempt in range(1, tries + 1):
            try:                                          # never give up: any look/plan error -> retry right away
                img, dep, q0 = self.look()
                det = m.cloth_markers.detect(img, dep, m.FX)
                if det is None or not det.get("tags"):
                    raise RuntimeError(f"{self.name}: cloth not seen")
                if det["tags"][m.NEAR_TAG]["how"] == "predicted":     # user: viewer shows "pinch" -> pinch it
                    print(f"{self.name}: tag {m.NEAR_TAG} hidden, using the predicted pinch point", flush=True)
                t = time.time()
                with PLAN_LOCK: plan = m.plan_side(det, dep, q0, a)      # user's 4 steps: side 5 cm, under, rotate one joint, pinch
            except Exception as ex:
                print(f"{self.name}: attempt {attempt} plan failed ({ex}), retrying", flush=True); continue
            print(f"{self.name}: planned in {time.time() - t:.0f} s", flush=True)
            if not waited:
                waited = True
                try: START.wait(timeout=30)
                except threading.BrokenBarrierError: pass
            il = [n for n, _ in plan].index("low")
            # user 2026-12-10: no stops - side spot, down, rotate, finish = ONE smooth motion; the unused
            # wrist-tag camera look (~4 s standstill) is gone
            self.r(op="path", qs=[self.cmd(q, G.GRIP_OPEN) for _, q in plan[:il + 1]] +
                   [self.cmd(q, G.GRIP_OPEN) for n, q in plan[il + 1:] if n.startswith("slide")], speed=30)
            grip_q = [q for n, q in plan if n.startswith("slide")][-1]
            lifts = [q for n, q in plan if n.startswith("lift")]
            if attempt == 1 or not getattr(self, "closed_once", False):   # user: both grab at the same time
                try: CLOSE.wait(timeout=30)
                except threading.BrokenBarrierError: pass
                self.closed_once = True
            self.r(op="path", qs=[self.cmd(grip_q, G.GRIP_CLOSED)], speed=60, duration=1.0)   # close over 1 s
            if lifts:                                     # small lift: one motion; no camera check (~4 s standstill,
                self.r(op="path", qs=[self.cmd(q, G.GRIP_CLOSED) for q in lifts], speed=20)   # never changed anything)
            ok = True
            print(f"{self.name}: closed and lifted (attempt {attempt})", flush=True)
            self.plan, self.q, self.z_plat = plan, lifts[-1], m.plan_flat.z_plat
            return ok                                     # never open after closing: keep holding even if the camera check says missed

    def step_targets(self, d, n, q=None, tol=0.08):
        """Joint targets for moving the grip by vector d (this arm's frame) in n straight steps, angle kept within tol rad."""
        q = self.q if q is None else q
        T = self.m.ik.fk(q); p0, f = T[:3, 3], T[:3, 0]; out = []
        for k in range(1, n + 1):
            try:
                t = p0 + d * k / n
                if getattr(self, "floor", None) is not None and t[2] < self.floor:
                    t[2] = self.floor                          # never below the needle-bottom floor
                q = self.m.solve_axes(t, q, f, 0.006, tol); out.append(q)
            except RuntimeError as ex:
                print(f"{self.name}: can't go further than {k - 1}/{n} steps ({ex})", flush=True); break
        return out


def together(sides, legs, label, speed=12.0):
    """legs: list of (per-arm displacement list, angle tolerance). Both arms glide through all legs in ONE smooth
    motion with the same duration; if one arm can't reach, both stop at the same step."""
    tg = [[] for _ in sides]; total = 0; ns = []
    for ds, tol in legs:
        n = max(1, int(np.ceil(max(np.linalg.norm(d) for d in ds) / 0.01))); total += n; ns.append(n)
        for i, (s, d) in enumerate(zip(sides, ds)):
            if len(tg[i]) == total - n:                   # still on track
                tg[i] += s.step_targets(d, n, tg[i][-1] if tg[i] else s.q, tol)
    k = min(len(t) for t in tg)
    if k == 0:
        print(f"{label}: can't move at all", flush=True); return 0, ns
    dur = max(np.abs(np.degrees(np.diff(np.array([s.q] + t[:k]), axis=0))).max(1).sum() / speed for s, t in zip(sides, tg))
    for s, t in zip(sides, tg):
        s.r.p.stdin.write(json.dumps({"op": "path", "qs": [s.cmd(q, s.m.GRIP_CLOSED) for q in t[:k]], "speed": speed,
                                      "duration": max(dur, 1.0)}) + "\n"); s.r.p.stdin.flush()
    for s, t in zip(sides, tg):
        s.r._get(); s.q = t[k - 1]
    print(f"{label}: moved {k}/{total} cm in {max(dur, 1.0):.1f} s; grips at " + ", ".join(f"{s.name} {np.round(s.m.ik.fk(s.q)[:3, 3], 3)}" for s in sides), flush=True)
    return k, ns


def tag_pos(s):
    """Real wrist-tag position (this arm's frame) from the camera, or None."""
    with FRAME_LOCK:
        img, dep = s.r.frame()
    tags = s.m.cloth_markers.decode_tags(img)
    if s.m.WRIST_TAG not in tags:
        return None
    return s.m.Rc.T @ (s.m.cam_pt(dep, *tags[s.m.WRIST_TAG]) - s.m.tc)


def level_pass(S, dist, step=0.02):
    """Both grips forward by dist in steps; after each step the camera-measured tag heights are brought back to
    where they started (the arms rise when they reach out). Returns how far it went (m)."""
    z0 = {s.name: tag_pos(s) for s in S}; went = 0.0; drop = 0.0; prof = [(0.0, 0.0)]
    while went < dist - 1e-6:
        k, _ = together(S, [([step * s.m.fwd_dir() for s in S], 0.18)], f"pass {100 * (went + step):.0f} cm")
        if k == 0:
            print("pass: out of reach", flush=True); break
        went += step
        rise = [p[2] - z0[s.name][2] for s in S for p in [tag_pos(s)] if p is not None and z0[s.name] is not None]
        if rise:
            dz = float(np.mean(rise)); print(f"pass: tags rose {100 * dz:+.1f} cm", flush=True)
            if abs(dz) > 0.003:
                together(S, [([np.array([0, 0, -dz]) for s in S], 0.08)], f"level {-100 * dz:+.1f} cm")
                drop += dz
        prof.append((went, drop))
    json.dump(prof, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "level_profile.json"), "w"))
    return went


def glide(S, dist):
    """ONE continuous level move forward by dist (no saved profile)."""
    n = max(1, int(round(dist / 0.01)))
    k, ns = together(S, [([dist / n * s.m.fwd_dir() for s in S], 0.18) for _ in range(n)], f"glide {100 * dist:.0f} cm")
    return dist * k / max(1, sum(ns))


def glide_to(S, T):
    """ONE continuous straight move of every grip to its target T[name] (this arm's frame). Returns how far
    forward (along fwd_dir) the grips went, for the back-off."""
    P = {s.name: s.m.ik.fk(s.q)[:3, 3].copy() for s in S}
    n = max(1, int(np.ceil(max(np.linalg.norm(T[s.name] - P[s.name]) for s in S) / 0.01)))
    k, ns = together(S, [([(T[s.name] - P[s.name]) / n for s in S], 0.18) for _ in range(n)], "glide to the needle")
    return float(np.mean([(T[s.name] - P[s.name]) @ s.m.fwd_dir() for s in S])) * k / max(1, sum(ns))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--up", type=float, default=0.105, help="final grip height above the platform top (m)")
    ap.add_argument("--small", type=float, default=0.04, help="first lift right after each grip (m)")
    ap.add_argument("--fwd", type=float, default=0.0, help="then both move forward toward the machine, up to this far / as far as both reach (m)")
    ap.add_argument("--glide", type=float, default=1, help="1 = after stretching, one continuous glide to the needle (measured from machine tag 9 every run), 0 = none")
    ap.add_argument("--needle-down", type=float, default=0.125, help="needle bottom = machine tag 9 centre minus this (m)")
    ap.add_argument("--side", type=float, default=0.10, help="glide target: each grip this far to its own side of the needle (m)")
    ap.add_argument("--let-go", type=int, default=1, help="1 = at the end of the glide, let go right away (user: that pose, then let go)")
    ap.add_argument("--past", type=float, default=0.09, help="glide target: both grips this far past the needle toward the machine (m)")
    ap.add_argument("--above", type=float, default=0.024, help="glide target: grips this far above the needle bottom (m)")
    ap.add_argument("--floor", type=float, default=0.006, help="grips never go lower than needle bottom + this (m)")
    ap.add_argument("--tries", type=int, default=100)
    ap.add_argument("--spread", type=float, default=0.03, help="after lifting, each arm moves this far away from the other (m)")
    ap.add_argument("--right-in", type=float, default=0.002, help="right jaw tip goes this far past the platform edge (m)")
    ap.add_argument("--left-in", type=float, default=0.012, help="left jaw tip goes this far past the platform edge (m)")
    ap.add_argument("--seq", type=int, default=0, help="1 = right arm pinches first, then left")
    ap.add_argument("--needle-shift", type=float, default=0.0, help="real needle is this far from the tag-9 guess toward the right arm (m); user 2026-12-10: cloth passed off-centre")
    ap.add_argument("--spread2", type=float, default=0.03, help="second spread, each arm, when the grips reach the needle line (m)")
    ap.add_argument("--flick", type=float, default=30.0, help="at the pedal: wrist_flex flicks this many deg to push it down (0 = off)")
    ap.add_argument("--sew", type=float, default=5.0, help="after the lever is down: foot pedal pressed this many seconds (0 = off)")
    ap.add_argument("--pedal", type=int, default=0, help="1 = after the glide: right lets go, goes to pose 1, walks the pedal path, holds the pedal down until let go (left keeps the cloth)")
    ap.add_argument("--pedal-path", default="-2,2.5,7.5;-2,7.5,7.5;-2,7.5,5", help="pedal path, cm corrections 'fwd,left,up' walked in order (user 2026-12-09: this one worked)")
    ap.add_argument("--loop", type=int, default=1, help="1 (default) = connect once, then Enter (or touch <TMP>/go_both) runs the pinch, again and again")
    a = ap.parse_args()
    R, L = Side("right", -a.right_in, 0, a.small), Side("left", -a.left_in, 0, a.small)
    rel = R.m.TMP + "release_both"; fwd_done = 0.0
    if os.path.exists(rel): os.remove(rel)
    if os.path.exists(rel):
        os.remove(rel)
    go = R.m.TMP + "go_both"; t0 = time.time()

    def typed():
        """--loop: a line typed in this terminal (Enter), else None. Never blocks."""
        if a.loop and not getattr(typed, "eof", False) and select.select([sys.stdin], [], [], 0)[0]:
            line = sys.stdin.readline()
            if line:
                return line.strip()
            typed.eof = True                               # stdin closed: only the files work
        return None
    typed.flush = lambda: sys.stdin.isatty() and termios.tcflush(sys.stdin, termios.TCIFLUSH)   # drop extra Enters

    def hold_until_let_go(why):
        """Keep holding (nothing opens) until Enter or touch <rel>. No timeout."""
        print(f"{why}: HOLDING. Enter or touch {rel} = let go", flush=True)
        typed.flush()
        while not os.path.exists(rel) and typed() != "":
            time.sleep(0.1)

    def pedal_step(f0):
        """Right lets go of the cloth (left keeps it), walks pose 1 -> pedal path (pedal_walk.py, live tag 9), holds the
        pedal down until let go, then backs out the same way to pose 1 -> pose 0."""
        spec = importlib.util.spec_from_file_location("pedal_walk", os.path.join(HERE, "pedal_walk.py"))
        pw = importlib.util.module_from_spec(spec); spec.loader.exec_module(pw)
        pw.PATH[:] = [[float(v) / 100 for v in p.split(",")] for p in a.pedal_path.split(";")]
        img, dep = f0 if f0 is not None else R.r.frame()
        steps = pw.plan(img, dep, ["centre", "approach", "pedal"])
        try:                                               # user 2026-12-10: FIRST the left lets go, then the right, then the pedal
            cl = L.m.Rc @ L.m.ik.fk(L.q)[:3, 3] + L.m.tc; cr = R.m.Rc @ R.m.ik.fk(R.q)[:3, 3] + R.m.tc
            so = L.m.Rc.T @ (cl - cr); so[2] = 0; so /= np.linalg.norm(so)
            L.move(L.q, L.m.GRIP_OPEN, 60); print("left let go of the cloth", flush=True)
            lb = L.step_targets(0.05 * so, 4, tol=0.3)
            if lb:
                L.r(op="path", qs=[L.cmd(q, L.m.GRIP_OPEN) for q in lb], speed=25)
            L.q = None
        except Exception as ex:
            print("left let-go:", ex, flush=True)
        R.move(R.q, RIGHT_RELEASE_OPEN, 60)                # right lets go, backs off like its normal let-go
        back_d = -fwd_done * R.m.fwd_dir() + [0, 0, 0.03]
        back = R.step_targets(back_d, max(4, int(np.ceil(np.linalg.norm(back_d) / 0.02))), tol=0.3)
        R.q_grip = R.q; R.q = None                         # right is no longer gripping
        print("right -> back off -> pose 1 -> pedal (one smooth motion)", flush=True)   # user: no stops
        got = R.r(op="path", qs=[R.cmd(q, RIGHT_RELEASE_OPEN) for q in (back or [])] +
                  [pw.m.to_cmd(q, g) for n, q, g in steps[1:]], speed=15)["q"]
        print(f"   reached {[round(got[j], 1) for j in pw.m.J[:4]]}", flush=True)
        if a.flick > 0:                                    # user 2026-12-10: push the pedal down by flicking the WRIST
            qf = steps[-1][1].copy(); z0 = pw.m.ik.fk(qf)[2, 3]   # (wrist_flex), not the elbow
            up = pw.m.ik.fk(qf + np.r_[0, 0, 0, 0.05, 0])[2, 3] > z0
            qf[3] += (-1 if up else 1) * np.radians(a.flick)      # the direction that drives the fingers down
            got = R.r(op="move", q=pw.m.to_cmd(qf, steps[-1][2]), speed=90)["q"]
            print(f"   wrist flick {a.flick:.0f} deg down: wrist_flex asked {pw.m.to_cmd(qf, 0)['wrist_flex']:.1f}, "
                  f"reached {got['wrist_flex']:.1f}", flush=True)
        if a.sew <= 0:                                     # no sewing: hold the lever until let go
            hold_until_let_go("right on the pedal (pedal down), left let go")
        print("right -> back out the same way to pose 0 (one smooth motion)", flush=True)   # user 2026-12-10: right arm
        R.r(op="path", qs=[pw.m.to_cmd(q, g) for n, q, g in reversed(steps[:-1])], speed=15)  # out FIRST, then sew
        if a.sew > 0:                                      # lever down, right arm out -> foot pedal servo runs the machine
            import subprocess
            print(f"foot pedal: press for {a.sew:.0f} s (machine sews)", flush=True)
            subprocess.run(["ssh", R.m.HOST, f"cd ~/sewing/camera && ~/lerobot-env/bin/python -u foot_pedal.py --hold {a.sew} 2>&1 | grep -v -i warning"])

    def one_run():                                         # tag 9 -> both pinch -> up/spread/fwd/glide -> hold until let go
        nonlocal fwd_done
        f0 = SHOT.get("right")                             # start frame (arms away from tag 9): the pedal plan uses it
        for s in (R, L):                                   # floor: machine tag 9 centre - 12.5 cm = needle bottom; stay a.floor above it
            s.floor = None; s.needle = None
            try:
                with FRAME_LOCK:
                    img, dep = SHOT[s.name] if s.name in SHOT else s.r.frame()
                t9 = s.m.cloth_markers.decode_tags(img).get(9)
                if t9 is not None:
                    s.needle = s.m.Rc.T @ (s.m.cam_pt(dep, *t9) - s.m.tc) - np.array([0, 0, a.needle_down])
                    s.floor = float(s.needle[2]) + a.floor
                    cm = np.asarray(s.m.cloth_markers.detect(img, dep, s.m.FX)["mask"]).astype(bool) & (dep > 0)
                    vv, uu = np.nonzero(cm); zz = dep[vv, uu]
                    c0 = np.median((np.stack([(uu - s.m.CX) / s.m.FX * zz, (vv - s.m.CY) / s.m.FY * zz, zz], 1) - s.m.tc) @ s.m.Rc, 0)
                    f = s.needle - c0; f[2] = 0; s.m.FWD = f / np.linalg.norm(f)        # forward = cloth -> needle, live
                    print(f"{s.name}: forward (cloth centre -> needle) {np.round(s.m.FWD, 2)}, cloth centre {np.round(c0, 3)}", flush=True)
                    print(f"{s.name}: needle bottom {np.round(s.needle, 3)} (tag 9 - {100 * a.needle_down:.1f} cm), "
                          f"grip floor z {100 * s.floor:.1f} cm", flush=True)
                else:
                    print(f"{s.name}: machine tag 9 not seen: NO floor", flush=True)
            except Exception as ex:
                print(f"{s.name}: floor failed ({ex}): NO floor", flush=True)
        ok, err = {}, {}
        def run(s):                                       # both arms plan + pinch AT THE SAME TIME
            for k in range(1, a.tries + 1):               # an error in this arm never touches the other arm: retry
                try:
                    ok[s.name] = s.pinch(a.tries); return
                except Exception as ex:
                    err[s.name] = ex; START.abort(); CLOSE.abort()       # other arm must not wait 30 s for this one
                    print(f"{s.name}: pinch error ({ex}), retry {k}/{a.tries}", flush=True)
                    if s.r.p.poll() is not None:
                        return                            # its arm server is gone: nothing left to retry
        th = [threading.Thread(target=run, args=(s,)) for s in (R, L)]
        if a.seq:                                         # right pinches first, then left (right keeps holding)
            START.abort(); CLOSE.abort()
            for t in th: t.start(); t.join()
        else:
            for t in th: t.start()
            for t in th: t.join()
        if R.q is None or L.q is None:                   # an arm never closed: the other keeps holding, nothing opens (camera "missed" no longer blocks)
            hold_until_let_go(f"NOT both gripped (ok {ok}, errors {err})")
            return
        S = [R, L]
        cam = lambda s: s.m.Rc @ s.m.ik.fk(s.q)[:3, 3] + s.m.tc          # grip point in the camera frame
        def away(s, o):                                                    # horizontal, away from the other grip
            d = s.m.Rc.T @ (cam(s) - cam(o)); d[2] = 0; return d / np.linalg.norm(d)
        print(f"grips {100 * np.linalg.norm(cam(R) - cam(L)):.1f} cm apart", flush=True)
        TABLE_UP = {"right": np.array([0.079, -0.039, 0.996]), "left": np.array([0.09, -0.029, 0.996])}   # table normal in each arm
        # frame, measured by the camera 2026-12-10: arm "up" is tilted 5 deg, so arm-up drifted back toward the camera
        legs = [([TABLE_UP[s.name] * (s.z_plat + a.up - s.m.ik.fk(s.q)[2, 3]) / TABLE_UP[s.name][2] for s in S], 0.08),
                ([a.spread * away(R, L), a.spread * away(L, R)], 0.18),
                ([a.fwd * s.m.fwd_dir() for s in S], 0.18)]
        if a.glide > 0 and all(s.needle is not None for s in S):   # user 2026-12-10: no stop between lift and glide:
            p0 = {s.name: s.m.ik.fk(s.q)[:3, 3].copy() for s in S}  # plan the glide from where the lift will end
            P2 = {s.name: p0[s.name] + sum(ds[i] for ds, _ in legs) for i, s in enumerate(S)}
            c2 = {s.name: s.m.Rc @ P2[s.name] + s.m.tc for s in S}
            side = np.linalg.norm(c2["right"] - c2["left"]) / 2; T = {}; D2 = {}; F2 = {}
            for s, o in ((R, L), (L, R)):
                d = s.m.Rc.T @ (c2[s.name] - c2[o.name]); d[2] = 0; d /= np.linalg.norm(d)
                f = s.m.fwd_dir(); f = f - f[2] * np.array([0, 0, 1.0]); f /= np.linalg.norm(f)
                tr = d if s is R else -d                                     # toward the right arm, this arm's frame
                T[s.name] = s.needle + side * d + np.array([0, 0, a.above]) + a.needle_shift * tr   # at the needle line
                D2[s.name] = a.spread2 * d; F2[s.name] = a.past * f
                print(f"{s.name}: glide target {np.round(T[s.name], 3)} = needle + {100 * side:.1f} cm side + "
                      f"{100 * a.needle_shift:.1f} cm toward the right arm, "
                      f"{100 * a.past:.0f} cm past, {100 * a.above:.0f} cm up", flush=True)
            n = max(1, int(np.ceil(max(np.linalg.norm(T[s.name] - P2[s.name]) for s in S) / 0.01)))
            legs += [([(T[s.name] - P2[s.name]) / n for s in S], 0.18) for _ in range(n)]   # glide to the needle line
            legs += [([D2[s.name] for s in S], 0.18)]                       # user 2026-12-10: spread AGAIN right under the needle
            n3 = max(1, int(np.ceil(a.past / 0.01)))
            legs += [([F2[s.name] / n3 for s in S], 0.18) for _ in range(n3)]   # then the rest of the way past it
            together(S, legs[:1], "straight up")                      # user 2026-12-10: only up first, THEN forward
            together(S, legs[1:], "spread + glide to needle + spread again + past (one motion)")
            fwd_done = float(np.mean([(s.m.ik.fk(s.q)[:3, 3] - p0[s.name]) @ s.m.fwd_dir() for s in S]))
            a_glide_done = True
        else:
            a_glide_done = False
        k, ns = together(S, legs, "up + spread + forward") if not a_glide_done else (0, [1, 1, 1])
        if not a_glide_done:
            fwd_done = np.clip(k - ns[0] - ns[1], 0, ns[2]) * a.fwd / ns[2]
        print(f"forward {100 * fwd_done:.0f} cm; grips {100 * np.linalg.norm(cam(R) - cam(L)):.1f} cm apart", flush=True)
        if a.glide > 0 and not a_glide_done:
            if all(s.needle is not None for s in S):          # target = needle (tag 9, this run) + side/past/above
                T = {}; side = np.linalg.norm(cam(R) - cam(L)) / 2   # user: keep the same distance between the arms
                for s, o in ((R, L), (L, R)):
                    f = s.m.fwd_dir(); f = f - f[2] * np.array([0, 0, 1.0]); f /= np.linalg.norm(f)
                    T[s.name] = s.needle + side * away(s, o) + a.past * f + np.array([0, 0, a.above])
                    print(f"{s.name}: glide target {np.round(T[s.name], 3)} = needle + {100 * side:.1f} cm side (same spacing), "
                          f"{100 * a.past:.0f} cm past, {100 * a.above:.0f} cm up", flush=True)
                fwd_done += glide_to(S, T)
            else:
                print("machine tag 9 not seen: no needle, no glide", flush=True)
        if a.pedal:                                        # user 2026-12-09: grip both, slide, right -> pose 1 -> pedal down
            pedal_step(f0)
            return
        if a.let_go:                                       # user: glide in (3 cm + 3 cm more), then let go - one script
            print("at the let-go pose: letting go", flush=True); return
        cmdf = R.m.TMP + "cmd_both"
        if os.path.exists(cmdf):
            os.remove(cmdf)
        print(f"HOLDING both ({time.time() - t0:.0f} s). echo 'fwd 3' > {cmdf} to nudge, touch {rel} to let go", flush=True)
        t2 = time.time()
        if a.loop:
            typed.flush()
        while not os.path.exists(rel):                 # no auto-release: holds until you let go
            t = typed()
            if t == "":                                    # --loop: Enter = let go
                break
            if t:                                          # --loop: 'fwd 3' typed here = same as the cmd file
                open(cmdf, "w").write(t)
            if os.path.exists(cmdf):
                try:
                    what, cm = open(cmdf).read().split()[:2]; d = float(cm) / 100; os.remove(cmdf)
                    if what == "fwd":
                        k2, n2 = together(S, [([d * s.m.fwd_dir() for s in S], 0.18)], f"fwd {cm} cm")
                        fwd_done += np.sign(d) * k2 * abs(d) / n2[0]
                    elif what == "up":
                        together(S, [([np.array([0, 0, d]) for s in S], 0.08)], f"up {cm} cm")
                    elif what == "spread":                     # stretch the cloth: each arm moves d away from the other
                        together(S, [([d * away(R, L), d * away(L, R)], 0.18)], f"spread {cm} cm each")
                        print(f"grips {100 * np.linalg.norm(cam(R) - cam(L)):.1f} cm apart", flush=True)
                    elif what == "pass":                       # forward in 2 cm steps, real (camera) tag height held level
                        fwd_done += level_pass(S, d)
                    elif what == "glide":                      # continuous version of pass, using the measured profile
                        fwd_done += glide(S, d)
                    else:
                        print("cmd must be 'fwd <cm>' or 'up <cm>'", flush=True)
                except Exception as ex:
                    print("cmd failed:", ex, flush=True)
                    if os.path.exists(cmdf):
                        os.remove(cmdf)
            time.sleep(0.3)

    def let_go(home):
        side_out = None                                    # user: LEFT opens, then slides sideways out of the cloth (no lift)
        rq = R.q if R.q is not None else getattr(R, "q_grip", None)     # --pedal: right already let go
        if L.q is not None and rq is not None:
            cl = L.m.Rc @ L.m.ik.fk(L.q)[:3, 3] + L.m.tc; cr = R.m.Rc @ R.m.ik.fk(rq)[:3, 3] + R.m.tc
            side_out = L.m.Rc.T @ (cl - cr); side_out[2] = 0; side_out /= np.linalg.norm(side_out)   # away from the right grip
        for s in (R, L):                                   # open, then back off away from the machine
            if s.r and s.q is not None:
                try:
                    rel_open = RIGHT_RELEASE_OPEN if s is R else s.m.GRIP_OPEN   # user: right opens less (machine is beside it)
                    s.move(s.q, rel_open, 60)
                    back_d = 0.05 * side_out if (s is L and side_out is not None) else -fwd_done * s.m.fwd_dir() + [0, 0, 0.03]
                    back = s.step_targets(back_d, max(4, int(np.ceil(np.linalg.norm(back_d) / 0.02))), tol=0.3)
                    if back:
                        s.r(op="path", qs=[s.cmd(q, rel_open) for q in back], speed=25)
                except Exception as ex:
                    print(s.name, "back-off:", ex)
            if home and s.r:                               # --loop: back to the pose it started in, torque stays on
                try:                                       # (gripper left open: no "gripper" key = not moved)
                    s.r(op="move", q={j: v for j, v in s.r.first["q"].items() if j != "gripper"}, speed=15)
                except Exception as ex:
                    print(s.name, "home:", ex)
            s.q = None
        R.q_grip = None

    try:
        t0 = time.time()
        def connect(s):                                    # a motor sometimes misses the first packets: retry
            for k in range(4):
                try:
                    return s.m.Remote()
                except RuntimeError as ex:
                    print(f"{s.name}: connect retry {k + 1} ({ex})", flush=True); time.sleep(1.5)
            raise RuntimeError(f"{s.name}: could not connect")
        R.r = connect(R); L.r = connect(L)
        print(f"both arms connected ({time.time() - t0:.0f} s)", flush=True)
        if not a.loop:
            one_run()
        m0 = {s.name: s.a.margin for s in (R, L)}
        while a.loop:
            for f in (go, rel):
                if os.path.exists(f):
                    os.remove(f)
            print(f"READY (arms connected, torque on). Enter or touch {go} = pinch; q + Enter or Ctrl-C = quit", flush=True)
            t = None; typed.flush()
            while t is None and not os.path.exists(go):
                t = typed(); time.sleep(0.05)
            if t == "q":
                break
            t0 = time.time()
            for s in (R, L):                               # every run starts exactly like a fresh program
                s.a.margin = m0[s.name]; s.q = None; s.m.FWD = None
            fwd_done = 0.0; START.reset(); CLOSE.reset()
            for s in (R, L): s.closed_once = False
            try:
                with FRAME_LOCK:                           # ONE frame (same camera) for tag 9 + both arms' first look
                    img, dep = R.r.frame()
                SHOT.update(right=(img, dep), left=(img, dep))
                print(f"go: frame in {time.time() - t0:.1f} s", flush=True)
                one_run()
            except Exception as ex:
                hold_until_let_go(f"run failed ({ex})")   # never let go on its own
            SHOT.clear()
            let_go(home=True)
            if any(s.r.p.poll() is not None for s in (R, L)):
                print("an arm server ended: stopping", flush=True); break
    except KeyboardInterrupt:
        print("interrupted")
    finally:
        if os.path.exists(rel):
            os.remove(rel)
        let_go(home=False)
        for s in (R, L):
            if s.r:
                s.r.quit()


if __name__ == "__main__":
    main()
