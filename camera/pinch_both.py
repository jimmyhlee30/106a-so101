"""Both arms, one program: right pinch + small lift, left pinch + small lift, both rise together,
both move forward together toward the machine, hold until released.

    sim/.venv/bin/python -u camera/pinch_both.py [--up 0.105] [--fwd 0.10] [--small 0.04]
Let go: touch <TMP>/release_both  (or Ctrl-C). Opens both grippers, backs off, arms go home, torque off.
Retries a missed grip up to --tries times (fresh camera look, 1 cm deeper each time).
"""
import argparse, importlib.util, json, os, sys, time
from types import SimpleNamespace
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def load(arm):
    os.environ["ARM"] = arm
    spec = importlib.util.spec_from_file_location(f"pinch_{arm}", os.path.join(HERE, "pinch_left.py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


class Side:
    def __init__(self, arm, margin, tilt, small):
        self.name, self.m = arm, load(arm)
        self.a = SimpleNamespace(margin=margin, jaw_z=0.0, tilt=tilt, steps=2, outside=0.015, lift=small)
        self.r = None; self.q = None; self.plan = None

    def cmd(self, q, grip):
        return self.m.to_cmd(q, grip)

    def send(self, q, grip, speed):
        self.r.p.stdin.write(json.dumps({"op": "move", "q": self.cmd(q, grip), "speed": speed}) + "\n"); self.r.p.stdin.flush()

    def move(self, q, grip, speed):
        self.send(q, grip, speed); return self.r._get()

    def look(self):
        img, dep = self.r.frame(); q = self.m.to_urdf(self.r(op="read")["q"])
        return img, dep, q

    def pinch(self, tries):
        m, a, G = self.m, self.a, self.m
        for attempt in range(1, tries + 1):
            img, dep, q0 = self.look()
            det = m.cloth_markers.detect(img, dep, m.FX)
            if det is None or not det.get("tags") or det["tags"][m.NEAR_TAG]["how"] == "predicted":
                raise RuntimeError(f"{self.name}: cloth or tag {m.NEAR_TAG} not seen")
            t = time.time(); plan = m.plan_flat(det, dep, q0, a); print(f"{self.name}: planned in {time.time() - t:.0f} s", flush=True)
            il = [n for n, _ in plan].index("low")
            self.move(plan[0][1], G.GRIP_OPEN, 40)
            for _, q in plan[1:il + 1]:
                self.move(q, G.GRIP_OPEN, 25)
            try:                                          # wrist-tag correction near the cloth
                i2, d2, qn = self.look(); e = m.tag4_error(i2, d2, qn)
            except Exception as ex:
                e = None; print(f"{self.name}: no wrist-tag check: {ex}")
            if e is not None and np.linalg.norm(e[:2]) < 0.05:
                e[2] = np.clip(e[2], -0.03, 0.03); print(f"{self.name}: wrist-tag correction mm {np.round(1000 * e)}", flush=True)
                plan = m.plan_flat(det, dep, qn, a, shift=-e); self.move(plan[il][1], G.GRIP_OPEN, 15)
            for n, q in plan[il + 1:]:
                if n.startswith("slide"):
                    self.move(q, G.GRIP_OPEN, 25)
            grip_q = [q for n, q in plan if n.startswith("slide")][-1]
            lifts = [q for n, q in plan if n.startswith("lift")]
            self.move(grip_q, G.GRIP_CLOSED, 60)
            for q in lifts:
                self.move(q, G.GRIP_CLOSED, 20)
            img3, dep3, _ = self.look()
            import cv2; cv2.imwrite(m.TMP + f"both_{self.name}_try{attempt}.png", img3)
            ok = m.cloth_lifted(img3, dep3, lifts[-1], m.plan_flat.z_plat)
            print(f"{self.name}: attempt {attempt} {'GRIPPED' if ok else 'missed'}", flush=True)
            self.plan, self.q, self.z_plat = plan, lifts[-1], m.plan_flat.z_plat
            if ok or attempt == tries:
                return ok
            self.move(lifts[-1], G.GRIP_OPEN, 60); self.move(plan[0][1], G.GRIP_OPEN, 40)
            a.margin -= 0.01

    def step_targets(self, d, n, q=None, tol=0.08):
        """Joint targets for moving the grip by vector d (this arm's frame) in n straight steps, angle kept within tol rad."""
        q = self.q if q is None else q
        T = self.m.ik.fk(q); p0, f = T[:3, 3], T[:3, 0]; out = []
        for k in range(1, n + 1):
            try:
                q = self.m.solve_axes(p0 + d * k / n, q, f, 0.006, tol); out.append(q)
            except RuntimeError as ex:
                print(f"{self.name}: can't go further than {k - 1}/{n} steps ({ex})", flush=True); break
        return out


def together(sides, legs, label, speed=12.0):
    """legs: list of (per-arm displacement list, angle tolerance). Both arms glide through all legs in ONE smooth
    motion with the same duration; if one arm can't reach, both stop at the same step."""
    tg = [[] for _ in sides]; total = 0
    for ds, tol in legs:
        n = max(1, int(np.ceil(max(np.linalg.norm(d) for d in ds) / 0.01))); total += n
        for i, (s, d) in enumerate(zip(sides, ds)):
            if len(tg[i]) == total - n:                   # still on track
                tg[i] += s.step_targets(d, n, tg[i][-1] if tg[i] else s.q, tol)
    k = min(len(t) for t in tg)
    if k == 0:
        print(f"{label}: can't move at all"); return 0
    dur = max(np.abs(np.degrees(np.diff(np.array([s.q] + t[:k]), axis=0))).max(1).sum() / speed for s, t in zip(sides, tg))
    for s, t in zip(sides, tg):
        s.r.p.stdin.write(json.dumps({"op": "path", "qs": [s.cmd(q, s.m.GRIP_CLOSED) for q in t[:k]], "speed": speed,
                                      "duration": max(dur, 1.0)}) + "\n"); s.r.p.stdin.flush()
    for s, t in zip(sides, tg):
        s.r._get(); s.q = t[k - 1]
    print(f"{label}: moved {k}/{total} cm in {max(dur, 1.0):.1f} s; grips at " + ", ".join(f"{s.name} {np.round(s.m.ik.fk(s.q)[:3, 3], 3)}" for s in sides), flush=True)
    return k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--up", type=float, default=0.105, help="final grip height above the platform top (m)")
    ap.add_argument("--small", type=float, default=0.04, help="first lift right after each grip (m)")
    ap.add_argument("--fwd", type=float, default=0.10, help="then both move this far toward the machine (m)")
    ap.add_argument("--tries", type=int, default=3)
    ap.add_argument("--spread", type=float, default=0.02, help="after lifting, each arm moves this far away from the other (m)")
    ap.add_argument("--right-in", type=float, default=0.002, help="right jaw tip goes this far past the platform edge (m)")
    ap.add_argument("--left-in", type=float, default=0.012, help="left jaw tip goes this far past the platform edge (m)")
    a = ap.parse_args()
    R, L = Side("right", -a.right_in, 0, a.small), Side("left", -a.left_in, 25, a.small)
    rel = R.m.TMP + "release_both"
    if os.path.exists(rel):
        os.remove(rel)
    try:
        t0 = time.time()
        R.r = R.m.Remote(); L.r = L.m.Remote()
        print(f"both arms connected ({time.time() - t0:.0f} s)", flush=True)
        if not R.pinch(a.tries):
            print("right: no grip after retries, holding what it has", flush=True)
        if not L.pinch(a.tries):
            print("left: no grip after retries, holding what it has", flush=True)
        S = [R, L]
        cam = lambda s: s.m.Rc @ s.m.ik.fk(s.q)[:3, 3] + s.m.tc          # grip point in the camera frame
        def away(s, o):                                                    # horizontal, away from the other grip
            d = s.m.Rc.T @ (cam(s) - cam(o)); d[2] = 0; return d / np.linalg.norm(d)
        print(f"grips {100 * np.linalg.norm(cam(R) - cam(L)):.1f} cm apart", flush=True)
        together(S, [([np.array([0, 0, s.z_plat + a.up - s.m.ik.fk(s.q)[2, 3]]) for s in S], 0.08),
                     ([a.spread * away(R, L), a.spread * away(L, R)], 0.18),
                     ([a.fwd * s.m.fwd_dir() for s in S], 0.18)], "up + spread + forward")
        print(f"grips {100 * np.linalg.norm(cam(R) - cam(L)):.1f} cm apart", flush=True)
        print(f"HOLDING both ({time.time() - t0:.0f} s). touch {rel} to let go", flush=True)
        t2 = time.time()
        while not os.path.exists(rel) and time.time() - t2 < 1800:
            time.sleep(0.3)
    except KeyboardInterrupt:
        print("interrupted")
    finally:
        if os.path.exists(rel):
            os.remove(rel)
        for s in (R, L):                                   # open, then back off away from the machine
            if s.r and s.q is not None:
                try:
                    s.move(s.q, s.m.GRIP_OPEN, 60)
                    back = s.step_targets(-a.fwd * s.m.fwd_dir() + [0, 0, 0.03], 8, tol=0.3)
                    if back:
                        s.r(op="path", qs=[s.cmd(q, s.m.GRIP_OPEN) for q in back], speed=25)
                except Exception as ex:
                    print(s.name, "back-off:", ex)
        for s in (R, L):
            if s.r:
                s.r.quit()


if __name__ == "__main__":
    main()
