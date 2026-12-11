"""Pinch both cloth edges, lift, then pass the cloth under the needle, retrying the height until it fits.

    sim/.venv/bin/python -u camera/needle_pass.py [--h -0.01] [--back 0.12] [--pass-dist 0.15]

1. Both arms pinch + lift (same as pinch_both.py).
2. The needle point (red dot in the viewer) is found with the D405 (needle.py).
3. READY pose: both grips at needle height + h, centred on the needle sideways, --back short of it,
   keeping their current spacing. The cloth hangs in a slight U between them.
4. Commands while holding (write one line to <TMP>/cmd_pass):
     pass          both grips glide forward together --pass-dist, in one smooth motion
     back          glide back to READY along the same path (never lets go)
     h <cm>        change the height by <cm> (e.g. "h 0.5", "h -0.5"), applied at READY
     fwd <cm>      extra forward/back nudge from where they are
     look          save a D405 frame (TMP/pass_look_N.png)
   Let go: touch <TMP>/release_pass (or Ctrl-C): opens both grips, backs off, torque off.
"""
import argparse, json, os, sys, time
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pinch_both as PB          # Side, together
import needle


def needle_cam(side, tries=5):
    """Needle point in the camera frame from a fresh D405 frame (pinhole rays; good to ~1 mm here)."""
    tr = needle.NeedleTracker(); m = side.m
    ray = lambda px: np.c_[(px[:, 0] - m.CX) / m.FX, (px[:, 1] - m.CY) / m.FY, np.ones(len(px))]
    for _ in range(tries):
        img, dep = side.r.frame()
        res = tr.locate(img, dep, ray)
        if res.get("ok") and res.get("p_cam") is not None:
            print(f"needle at pixel {np.round(res['px'])}, {res['inliers']} matches, "
                  f"cam {np.round(100 * res['p_cam'], 1)} cm", flush=True)
            cv2.imwrite(m.TMP + "pass_needle.png", needle.draw(img.copy(), res, tr))
            return res["p_cam"]
        time.sleep(0.5)
    raise RuntimeError("needle not found by the camera (plate covered? reference stale?)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h", type=float, default=-0.01, help="grip height relative to the needle point (m)")
    ap.add_argument("--back", type=float, default=0.12, help="READY: grip midpoint this far before the needle (m)")
    ap.add_argument("--pass-dist", type=float, default=0.15, help="'pass' moves forward this far (m)")
    ap.add_argument("--speed", type=float, default=10.0, help="joint speed for glides (deg/s); lower = smoother")
    ap.add_argument("--small", type=float, default=0.04)
    ap.add_argument("--up", type=float, default=0.105, help="lift height above the platform after pinching (m)")
    ap.add_argument("--spread", type=float, default=0.02)
    ap.add_argument("--tries", type=int, default=3)
    ap.add_argument("--right-in", type=float, default=0.002)
    ap.add_argument("--left-in", type=float, default=0.012)
    a = ap.parse_args()

    R, L = PB.Side("right", -a.right_in, 0, a.small), PB.Side("left", -a.left_in, 25, a.small)
    S = [R, L]; T = R.m.TMP; os.makedirs(T, exist_ok=True)
    rel, cmdf = T + "release_pass", T + "cmd_pass"
    for f in (rel, cmdf):
        if os.path.exists(f):
            os.remove(f)

    # world frame W = left arm base (z up); conversions per arm
    RL, tL = L.m.Rc, L.m.tc
    to_W = lambda s, p: RL.T @ (s.m.Rc @ p + s.m.tc - tL)            # point, arm s frame -> W
    dir_to_arm = lambda s, d: s.m.Rc.T @ RL @ d                       # direction, W -> arm s frame
    grip_W = lambda s: to_W(s, s.m.ik.fk(s.q)[:3, 3])
    glide = lambda d_W, label, tol=0.18: PB.together(S, [([dir_to_arm(s, d_W[i]) for i, s in enumerate(S)], tol)],
                                                    label, speed=a.speed)

    try:
        t0 = time.time()
        R.r = R.m.Remote(); L.r = L.m.Remote()
        print(f"both arms connected ({time.time() - t0:.0f} s)", flush=True)
        n_cam = needle_cam(R)                                # look BEFORE the cloth is lifted in front of it
        n_W = RL.T @ (n_cam - tL)
        for s in S:
            if not s.pinch(a.tries):
                print(f"{s.name}: no grip after retries, holding what it has", flush=True)
        cam = lambda s: s.m.Rc @ s.m.ik.fk(s.q)[:3, 3] + s.m.tc
        def away(s, o):
            d = s.m.Rc.T @ (cam(s) - cam(o)); d[2] = 0; return d / np.linalg.norm(d)
        PB.together(S, [([np.array([0, 0, s.z_plat + a.up - s.m.ik.fk(s.q)[2, 3]]) for s in S], 0.08),
                        ([a.spread * away(R, L), a.spread * away(L, R)], 0.18)], "up + spread", speed=a.speed)

        f = L.m.fwd_dir(); f[2] = 0; f /= np.linalg.norm(f)          # forward, in W (= left arm frame)
        lat = np.cross([0, 0, 1], f)
        g = [grip_W(s) for s in S]; mid = (g[0] + g[1]) / 2
        print(f"needle in W {np.round(100 * n_W, 1)} cm; grip mid {np.round(100 * mid, 1)} cm; "
              f"grips {100 * np.linalg.norm(g[0] - g[1]):.1f} cm apart", flush=True)
        h = a.h; state = {"fwd": 0.0}

        def ready_targets():
            out = []
            for gi in g:
                o = gi - mid
                t = n_W + (o @ lat) * lat + (o @ f - a.back) * f
                t[2] = n_W[2] + h; out.append(t)
            return out

        def go_ready(label):
            cur = [grip_W(s) for s in S]; tg = ready_targets()
            k, ns = glide([t - c for t, c in zip(tg, cur)], label)
            state["fwd"] = 0.0
            err = max(np.linalg.norm(grip_W(s) - t) for s, t in zip(S, tg))
            print(f"READY at h = {100 * h:+.1f} cm vs needle (off by {1000 * err:.0f} mm)", flush=True)

        go_ready("to READY")
        print(f"HOLDING at READY ({time.time() - t0:.0f} s). Commands -> {cmdf}: pass | back | h <cm> | fwd <cm> | look;"
              f"  touch {rel} to let go", flush=True)
        nlook = 0; t2 = time.time()
        while not os.path.exists(rel) and time.time() - t2 < 3600:
            if os.path.exists(cmdf):
                try:
                    parts = open(cmdf).read().split(); os.remove(cmdf)
                    c = parts[0] if parts else ""
                    if c == "pass":
                        d = a.pass_dist - state["fwd"]
                        k, ns = glide([d * f, d * f], f"pass {100 * d:.0f} cm")
                        state["fwd"] += d * k / ns[0]
                    elif c == "back":
                        go_ready("back to READY")
                    elif c == "h":
                        h += float(parts[1]) / 100
                        go_ready(f"h -> {100 * h:+.1f} cm")
                    elif c == "fwd":
                        d = float(parts[1]) / 100
                        k, ns = glide([d * f, d * f], f"fwd {parts[1]} cm")
                        state["fwd"] += d * k / ns[0]
                    elif c == "look":
                        img, _ = R.r.frame(); nlook += 1
                        cv2.imwrite(T + f"pass_look_{nlook}.png", img); print(f"saved pass_look_{nlook}.png", flush=True)
                    else:
                        print("commands: pass | back | h <cm> | fwd <cm> | look", flush=True)
                    print(f"now: h {100 * h:+.1f} cm, forward {100 * state['fwd']:.1f} cm from READY", flush=True)
                except Exception as ex:
                    print("cmd failed:", ex, flush=True)
            time.sleep(0.2)
    except KeyboardInterrupt:
        print("interrupted")
    finally:
        if os.path.exists(rel):
            os.remove(rel)
        for s in S:                                          # open, lift a bit, back off toward the start
            if s.r and s.q is not None:
                try:
                    s.move(s.q, s.m.GRIP_OPEN, 60)
                    back = s.step_targets(np.array([0, 0, 0.04]), 4, tol=0.3)
                    if back:
                        s.r(op="path", qs=[s.cmd(q, s.m.GRIP_OPEN) for q in back], speed=25)
                except Exception as ex:
                    print(s.name, "back-off:", ex)
        for s in S:
            if s.r:
                s.r.quit()


if __name__ == "__main__":
    main()
