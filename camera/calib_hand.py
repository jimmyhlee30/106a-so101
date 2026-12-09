"""Hand-guided hand-eye data collection for the left arm. No motor runs: you move the limp arm by hand.

    sim/.venv/bin/python camera/calib_hand.py [--out /tmp/handeye_hand] [--min 15]

For each pose: hold the arm still with the wrist tag (tag 4) facing the D405, press ENTER. The Jetson reads
the joint angles and grabs a frame; this script checks that tag 4 is readable and big enough, and says
"saved" or "re-pose". Type q to finish (needs --min saved poses). The D405 viewer must be running
(http://dwijen:8080) and the camera must not move until the fit is done.

Writes <out>/poses.json plus c##.png / d##.npy for each saved pose.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cloth_markers  # noqa: E402

HOST = os.environ.get("JETSON", "dwijen@dwijen")
J5 = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
MIN_SIDE_PX = 28          # tag must be at least this big in the image to be located accurately
MAX_MOVED_DEG = 1.0       # the arm must be still between reading the joints twice


def tag_quality(img, dep, min_side=MIN_SIDE_PX, tag=4):
    """(ok, message, centre_px, side_px) for a wrist tag in a frame (4 = left arm, 3 = right)."""
    tags = cloth_markers.decode_tags(img, corners=True)
    if tag not in tags:
        return False, f"tag {tag} not readable (turn the tag toward the camera / bring it closer)", None, 0
    c = tags[tag]
    sides = [np.linalg.norm(c[k] - c[(k + 1) % 4]) for k in range(4)]
    side = float(np.mean(sides))
    centre = c.mean(0)
    u, v = int(centre[0]), int(centre[1])
    win = dep[max(v - 6, 0):v + 7, max(u - 6, 0):u + 7]
    valid = float((win > 0).mean()) if win.size else 0.0
    if side < min_side:
        return False, f"tag {tag} is too small ({side:.0f} px; need {min_side}): bring it closer to the camera", centre, side
    if valid < 0.5:
        return False, f"no depth reading on tag {tag} (too close, or glare): move it a little", centre, side
    return True, f"tag {tag} at ({centre[0]:.0f},{centre[1]:.0f}), {side:.0f} px", centre, side


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="/tmp/handeye_hand")
    ap.add_argument("--min", type=int, default=15, help="saved poses needed before q finishes")
    ap.add_argument("--min-side", type=int, default=MIN_SIDE_PX,
                    help="smallest tag side in pixels (about 20 is still fine for far poses)")
    ap.add_argument("--resume", action="store_true", help="keep the poses already in <out>/poses.json and add to them")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    poses_path = f"{a.out}/poses.json"
    saved = []
    if a.resume:
        saved = json.load(open(poses_path))["poses"]
        print(f"resuming with {len(saved)} saved poses")
    elif os.path.exists(poses_path):
        raise SystemExit(f"{poses_path} already holds saved poses: add --resume, or pick another --out")

    srv = subprocess.Popen(
        ["ssh", HOST, "cd ~/jimmy-so101 && PYTHONDONTWRITEBYTECODE=1 ~/lerobot-env/bin/python -u calib_hand_server.py"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

    def reply():
        for line in srv.stdout:
            if line.startswith("{"):
                return json.loads(line)
        raise SystemExit("the Jetson reader stopped")

    first = reply()
    print("connected. arm now:", first.get("q"))
    print("The arm stays LIMP: support it. Keep clear of the camera: do not bump it.\n")
    try:
        while True:
            n = len(saved)
            cmd = input(f"[{n} saved] move the arm, tag 4 toward the camera, hold still, ENTER  (q = finish): ").strip().lower()
            if cmd == "q":
                if n >= a.min:
                    break
                print(f"  need at least {a.min} poses ({a.min - n} more).")
                continue
            srv.stdin.write("snap\n"); srv.stdin.flush()
            r = reply()
            if "error" in r:
                print("  ", r["error"]); continue
            k = r["i"]                                                  # the Jetson's number for this frame
            i = max((p["i"] for p in saved), default=-1) + 1            # ours: never overwrite a saved pose
            subprocess.run(["scp", "-q", f"{HOST}:/tmp/handeye3/c{k:02d}.png", f"{a.out}/c{i:02d}.png"], check=True)
            subprocess.run(["scp", "-q", f"{HOST}:/tmp/handeye3/d{k:02d}.npy", f"{a.out}/d{i:02d}.npy"], check=True)
            img, dep = cv2.imread(f"{a.out}/c{i:02d}.png"), np.load(f"{a.out}/d{i:02d}.npy")
            ok, msg, centre, side = tag_quality(img, dep, a.min_side)
            if r["moved_deg"] > MAX_MOVED_DEG:
                ok, msg = False, f"the arm moved {r['moved_deg']:.1f} deg while taking the picture: hold it still"
            q = dict(zip(J5, r["q_deg"]))
            if ok:
                saved.append({"i": i, "q_deg": r["q_deg"], "tag_px": centre.tolist(), "tag_side_px": side})
                spread = {j: f"{min(p['q_deg'][k] for p in saved):.0f}..{max(p['q_deg'][k] for p in saved):.0f}"
                          for k, j in enumerate(J5)}
                print(f"   saved: {msg}\n   joints {[round(v) for v in r['q_deg']]}   range so far {spread}")
            else:
                print(f"   NOT saved, re-pose: {msg}")
    except (KeyboardInterrupt, EOFError):
        print("\nstopped.")
    finally:
        try:
            srv.stdin.write("quit\n"); srv.stdin.flush()
        except Exception:
            pass
        srv.terminate()
        json.dump({"poses": saved}, open(f"{a.out}/poses.json", "w"), indent=1)
        print(f"{len(saved)} poses saved in {a.out}/poses.json")


if __name__ == "__main__":
    main()
