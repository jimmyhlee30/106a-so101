"""Right arm only: grip the cloth at its pinch point (same plan + 1 s close as pinch_both), lift --lift,
slide --cm to the RIGHT as seen in the viewer image (negative = left), set it down, open, back to the
approach pose, then home + torque off.
    sim/.venv/bin/python -u camera/nudge_right.py [--cm 1]
"""
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pinch_both as PB

ap = argparse.ArgumentParser()
ap.add_argument("--cm", type=float, default=1.0, help="slide this far to the right in the viewer image (cm)")
ap.add_argument("--lift", type=float, default=0.01, help="lift while sliding (m)")
a = ap.parse_args()

s = PB.Side("right", -0.002, 0, a.lift)            # same right-arm settings as pinch_both
PB.START.abort()                                    # one arm only: don't wait for the other
s.r = s.m.Remote()
try:
    img, dep = s.r.frame()                          # live forward direction, exactly as pinch_both main()
    t9 = s.m.cloth_markers.decode_tags(img).get(9)
    if t9 is not None:
        needle = s.m.Rc.T @ (s.m.cam_pt(dep, *t9) - s.m.tc)
        cm = np.asarray(s.m.cloth_markers.detect(img, dep, s.m.FX)["mask"]).astype(bool) & (dep > 0)
        vv, uu = np.nonzero(cm); zz = dep[vv, uu]
        c0 = np.median((np.stack([(uu - s.m.CX) / s.m.FX * zz, (vv - s.m.CY) / s.m.FY * zz, zz], 1) - s.m.tc) @ s.m.Rc, 0)
        f = needle - c0; f[2] = 0; s.m.FWD = f / np.linalg.norm(f)
    s.pinch(1)
    if s.q is None:
        raise RuntimeError("no grip plan")
    right = s.m.Rc.T @ np.array([1.0, 0, 0]); right[2] = 0; right /= np.linalg.norm(right)   # image-right, arm frame
    qs = s.step_targets(a.cm / 100 * right, 2, tol=0.3)
    if qs:
        s.r(op="path", qs=[s.cmd(q, s.m.GRIP_CLOSED) for q in qs], speed=10); s.q = qs[-1]
    print(f"right: slid {a.cm:.1f} cm ({len(qs)}/2 steps)", flush=True)
    down = s.step_targets(np.array([0, 0, -a.lift]), 1, tol=0.3)
    if down:
        s.move(down[-1], s.m.GRIP_CLOSED, 10); s.q = down[-1]
    s.move(s.q, s.m.GRIP_OPEN, 60)                  # let go
    s.move(s.plan[0][1], s.m.GRIP_OPEN, 40)         # back out to the approach pose (same as a retry)
    print("right: released", flush=True)
finally:
    s.r.quit()                                      # arm server: home + torque off
