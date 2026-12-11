"""Calibration with SMALL moves near the machine, centred in the camera image.
1. glide to a start pose where the wrist tag is visible, 2. step the wrist (small moves) until the tag is at the
target pixel, 3. 20 small poses around there, saving frames, 4. glide back to rest, torque off.
    ARM=right ~/lerobot-env/bin/python center_sweep.py --start=-20,-50,20,0,0 --out /tmp/heRc
"""
import argparse, json, os, random, signal, sys, time
import numpy as np, cv2
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.expanduser("~/sewing/camera"))
import calib_sweep as CS
from calib_sweep import J5, glide, fresh_frame, check_targets, connect_jump_free, Abort

TAG = {"left": 4, "right": 3}[os.environ.get("ARM", "left")]
DET = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_25h9))


def tag_px(dst, i):
    fresh_frame(time.time(), dst, i)
    img = cv2.imread(f"{dst}/c{i:02d}.png"); c, ids, _ = DET.detectMarkers(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    if ids is None or TAG not in ids.ravel():
        return None
    return c[list(ids.ravel()).index(TAG)].reshape(4, 2).mean(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True, help="pan,lift,elbow,wrist_flex,roll (deg) with the tag visible")
    ap.add_argument("--target", default="640,330", help="pixel to bring the tag to")
    ap.add_argument("--out", default="/tmp/hec")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--big", type=int, default=0, help="use this many of calib_sweep's big offsets (roll 0) instead of small ones")
    ap.add_argument("--offsets", help="JSON file: list of (pan,lift,elbow,flex,roll) offsets to use instead of --big / small")
    ap.add_argument("--centre", help="skip centring: use this pose (pan,lift,elbow,flex,roll)")
    a = ap.parse_args()
    start = dict(zip(J5, map(float, a.start.split(",")))); tgt = np.array(list(map(float, a.target.split(","))))
    check_targets(start); os.makedirs(a.out + "/servo", exist_ok=True); os.makedirs(a.out, exist_ok=True)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    arm = connect_jump_free(); rest = arm.read(); rec = []
    print("rest:", {j: round(rest[j], 1) for j in J5}, flush=True)
    try:
        glide(arm, start, CS.TRANSIT_SPEED); time.sleep(0.8)
        q = dict(start); k = 0
        if a.centre:
            raise StopIteration
        px = tag_px(a.out + "/servo", k); k += 1
        if px is None:
            raise Abort("tag not visible at the start pose")
        print("tag at", px.round(), "target", tgt, flush=True)
        # Jacobian of the tag pixel wrt pan / lift / elbow, by small probes (3 deg)
        JS = ["shoulder_pan", "shoulder_lift", "elbow_flex"]; Jm = np.zeros((2, 3))
        for c, j in enumerate(JS):
            q2 = dict(q); q2[j] += 3; check_targets(q2); glide(arm, q2, 8); time.sleep(0.6)
            p2 = tag_px(a.out + "/servo", k); k += 1
            if p2 is not None:
                Jm[:, c] = (p2 - px) / 3
            glide(arm, q, 8); time.sleep(0.3)
        print("J px/deg:\n", Jm.round(1), flush=True)
        for it in range(20):
            e = tgt - px
            if np.linalg.norm(e) < 30:
                break
            dq = np.clip(np.linalg.pinv(Jm, rcond=0.05) @ e, -3, 3)
            q2 = dict(q)
            for c, j in enumerate(JS):
                q2[j] += dq[c]
            check_targets(q2); glide(arm, q2, 8); time.sleep(0.6)
            p2 = tag_px(a.out + "/servo", k); k += 1
            if p2 is None:
                print("tag lost; back and half the step", flush=True); glide(arm, q, 8)
                Jm *= 2; continue
            Jm += np.outer((p2 - px) - Jm @ dq, dq) / max(dq @ dq, 1e-6)      # Broyden update
            q, px = q2, p2
            print(f"step {it}: tag {px.round()} err {np.linalg.norm(tgt - px):.0f} px  q {[round(q[j], 1) for j in J5]}", flush=True)
        centre = dict(q)
        return_centre(arm, centre, a, rec)
    except StopIteration:
        return_centre(arm, dict(start), a, rec)
    except (Abort, KeyboardInterrupt, Exception) as e:
        print("STOPPING:", repr(e), "- returning to rest", flush=True)
    finally:
        try:
            glide(arm, {j: rest[j] for j in J5}, CS.TRANSIT_SPEED, check=False); print("at rest; torque off", flush=True)
        except Exception as e:
            print("could not return to rest:", repr(e), "- torque off, support the arm", flush=True)
        arm.close()
        json.dump({"rest": rest, "poses": rec}, open(f"{a.out}/poses.json", "w"), indent=1)
        print("saved", a.out, flush=True)


def return_centre(arm, centre, a, rec):
    if True:
        print("CENTRE pose:", {j: round(centre[j], 1) for j in J5}, flush=True)
        r = random.Random(1)
        if a.offsets:
            offs = [tuple(o) for o in json.load(open(a.offsets))]
        elif a.big:
            offs = [(0, 0, 0, 0, 0)] + [o[:4] + (0.0,) for o in CS.BIG[1:a.big + 1]]
        else:
          offs = [(0, 0, 0, 0, 0)] + [(r.uniform(-8, 8), r.uniform(-8, 8), r.uniform(-10, 10), r.uniform(-15, 15),
                                     0.0) for _ in range(a.n - 1)]
        seen = 0
        for i, off in enumerate(offs):
            t = {j: centre[j] + o for j, o in zip(J5, off)}
            try:
                check_targets(t)
            except Exception as ex:
                print(i, "skip:", ex); continue
            glide(arm, t, CS.COLLECT_SPEED); time.sleep(0.8)
            qq = arm.read(); fresh_frame(time.time(), a.out, i)
            img = cv2.imread(f"{a.out}/c{i:02d}.png"); _, ids, _ = DET.detectMarkers(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
            ok = ids is not None and TAG in ids.ravel(); seen += ok
            rec.append({"i": i, "q_deg": [qq[j] for j in J5]})
            print(i, [round(qq[j], 1) for j in J5], "tag" if ok else "NO TAG", flush=True)
        print(f"tag seen in {seen}/{len(rec)}", flush=True)


if __name__ == "__main__":
    main()
