"""Practice the lever press with the right arm only: home -> pose 0 -> pose 1, then N times:
pose 1 -> pedal path (one smooth motion) -> wrist flick down -> hold -> back up the same path to pose 1.
Then pose 0 -> home, torque off. Same plan as pinch_both --pedal (pedal_walk.py + paddle_point.json, live tag 9).

    sim/.venv/bin/python -u camera/pedal_practice.py [--reps 3] [--hold 2] [--flick 30] [--path "-2,2.5,7.5;-2,7.5,7.5;-2,7.5,-7"]
"""
import argparse, importlib.util, json, os, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("pedal_walk", os.path.join(HERE, "pedal_walk.py"))
pw = importlib.util.module_from_spec(spec); spec.loader.exec_module(pw)
m = pw.m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--hold", type=float, default=2.0, help="seconds pressed each time")
    ap.add_argument("--flick", type=float, default=30.0, help="wrist_flex flick down at the pedal (deg, 0 = off)")
    ap.add_argument("--path", default="-2,2.5,7.5;-2,7.5,7.5;-2,7.5,-7", help="same as pinch_both --pedal-path")
    ap.add_argument("--speed", type=float, default=15.0)
    a = ap.parse_args()
    pw.PATH[:] = [[float(v) / 100 for v in p.split(",")] for p in a.path.split(";")]
    r = m.Remote()
    try:
        g0 = r(op="read")["q"]["gripper"]; home = m.to_urdf(pw.HOME)
        print("-> home", flush=True); r(op="move", q=m.to_cmd(home, g0), speed=a.speed)
        img, dep = r.frame(); steps = pw.plan(img, dep, ["centre", "approach", "pedal"])
        print("-> pose 0 -> pose 1", flush=True)
        r(op="path", qs=[m.to_cmd(q, g) for n, q, g in steps[:2]], speed=a.speed)
        down = [m.to_cmd(q, g) for n, q, g in steps[2:]]; up = [m.to_cmd(q, g) for n, q, g in reversed(steps[1:-1])]
        qf = steps[-1][1].copy(); z0 = m.ik.fk(qf)[2, 3]
        qf[3] += (-1 if m.ik.fk(qf + np.r_[0, 0, 0, 0.05, 0])[2, 3] > z0 else 1) * np.radians(a.flick)
        for k in range(1, a.reps + 1):
            print(f"rep {k}/{a.reps}: pose 1 -> pedal", flush=True)
            got = r(op="path", qs=down, speed=a.speed)["q"]
            print(f"   reached {[round(got[j], 1) for j in m.J[:4]]}", flush=True)
            if a.flick > 0:
                got = r(op="move", q=m.to_cmd(qf, steps[-1][2]), speed=90)["q"]
                print(f"   flick: wrist_flex asked {m.to_cmd(qf, 0)['wrist_flex']:.1f} reached {got['wrist_flex']:.1f}", flush=True)
            time.sleep(a.hold)
            if a.flick > 0:
                r(op="move", q=down[-1], speed=90)                 # un-flick before backing out
            print(f"rep {k}/{a.reps}: back to pose 1", flush=True)
            r(op="path", qs=up, speed=a.speed)
        print("-> pose 0 -> home", flush=True)
        r(op="path", qs=[m.to_cmd(steps[0][1], steps[0][2]), m.to_cmd(home, g0)], speed=a.speed)
        r.p.stdin.write(json.dumps({"op": "quit", "home": False}) + "\n"); r.p.stdin.flush()
        r.p.wait(timeout=20); print("home, torque off", flush=True)
    except BaseException:
        r.quit(); raise


if __name__ == "__main__":
    main()
