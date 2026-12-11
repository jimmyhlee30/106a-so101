"""Hand-eye calibration run for the left ("camera") arm, in one process so torque stays on throughout.

Runs on the Jetson, next to the D405 viewer (live_view.py must be running):

    PYTHONDONTWRITEBYTECODE=1 ~/lerobot-env/bin/python calib_run.py [--out /tmp/handeye2] [--check]

1. connects without a jump (goal position := present position before torque comes on),
2. glides from where the arm rests to an open working pose, slowly, in small steps,
3. visits the same 21 poses as handeye_collect.py --big around that pose, saving the joint angles
   and the viewer's latest colour + depth frame at each,
4. glides back to where it started and only then turns torque off.

Guards: joint limits (arm_io.LIMITS), a per-tick step well under 1 deg, and a stall watchdog (a joint
more than STALL_DEG away from where it was commanded aborts the run). Any abort, Ctrl-C or SIGTERM
glides back to the rest pose before torque is cut. Only reads arm_io.py from ~/sewing/camera; it
writes nothing there.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import signal
import sys
import time

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.expanduser("~/sewing/camera"))
from arm_io import HZ, JOINTS, LIMITS, Arm  # noqa: E402

J5 = JOINTS[:5]
LATEST = "/tmp/sewing_latest_"
OPEN_POSE = {"shoulder_pan": 20.0, "shoulder_lift": -50.0, "elbow_flex": 20.0, "wrist_flex": 0.0, "wrist_roll": 0.0}
TRANSIT_SPEED = 10.0      # deg/s while going to / from the open pose
COLLECT_SPEED = 15.0      # deg/s between calibration poses (same as handeye_collect.py)
STALL_DEG = 10.0          # abort if a joint lags its command by more than this
_r = random.Random(0)     # the same 20 offsets as handeye_collect.py --big
BIG = [(0, 0, 0, 0, 0)] + [(_r.uniform(-25, 25), _r.uniform(-30, 3), _r.uniform(-45, 3),
                            _r.uniform(-35, 30), _r.uniform(-35, 35)) for _ in range(20)]


class Abort(Exception):
    pass


def connect_jump_free():
    """Same setup as LeRobot's SO101Follower.configure, plus Goal_Position := Present_Position while torque is off."""
    from lerobot.motors.feetech import OperatingMode

    arm = Arm(torque=False)                      # opens the bus only; torque untouched
    bus = arm.robot.bus
    with bus.torque_disabled():
        bus.configure_motors()
        for m in bus.motors:
            bus.write("Operating_Mode", m, OperatingMode.POSITION.value)
            bus.write("P_Coefficient", m, 16)
            bus.write("I_Coefficient", m, 0)
            bus.write("D_Coefficient", m, 32)
            if m == "gripper":
                bus.write("Max_Torque_Limit", m, 500)
                bus.write("Protection_Current", m, 250)
                bus.write("Overload_Torque", m, 25)
        bus.sync_write("Goal_Position", bus.sync_read("Present_Position"))
    return arm                                    # torque comes back on when the block exits


def check_targets(target):
    for j in J5:
        lo, hi = LIMITS[j]
        if not lo <= target[j] <= hi:
            raise Abort(f"{j}={target[j]:.1f} is outside its limit {lo}..{hi}")


def glide(arm, target, speed, check=True):
    """Cosine-eased move of all 5 arm joints to `target`; the gripper stays where it is.
    check=False only for the way back to the rest pose, which is wherever the arm started."""
    if check:
        check_targets(target)
    start = arm.read()
    dist = max(abs(target[j] - start[j]) for j in J5)
    steps = max(int(max(dist / speed, 0.5) * HZ), 1)
    for i in range(1, steps + 1):
        s = 0.5 - 0.5 * math.cos(math.pi * i / steps)
        cmd = {j: start[j] + s * (target[j] - start[j]) for j in J5}
        arm.robot.send_action({**{f"{j}.pos": cmd[j] for j in J5}, "gripper.pos": start["gripper"]})
        time.sleep(1 / HZ)
        if i % 5 == 0:
            now = arm.read()
            lag = max(abs(now[j] - cmd[j]) for j in J5)
            if lag > STALL_DEG:
                raise Abort(f"a joint is {lag:.1f} deg behind its command (blocked?)")
    time.sleep(0.4)
    return arm.read()


def fresh_frame(after, dst, i):
    t0 = time.time()
    while os.path.getmtime(LATEST + "color.png") < after + 0.3:
        if time.time() - t0 > 5:
            raise Abort("the viewer is not writing frames (is live_view.py running?)")
        time.sleep(0.1)
    shutil.copy(LATEST + "color.png", f"{dst}/c{i:02d}.png")
    shutil.copy(LATEST + "depth.npy", f"{dst}/d{i:02d}.npy")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="/tmp/handeye2")
    ap.add_argument("--open", default=None, help="centre pose: pan,lift,elbow,wrist_flex,roll (deg)")
    ap.add_argument("--scale", default="1,1,1,1,1", help="multiply the random offsets per joint")
    ap.add_argument("--probe", action="store_true", help="only go to the centre pose, save one frame, come back")
    ap.add_argument("--check", action="store_true", help="only print the plan and read the arm; no torque, no motion")
    a = ap.parse_args()

    global BIG
    open_pose = dict(OPEN_POSE) if a.open is None else dict(zip(J5, map(float, a.open.split(","))))
    sc = list(map(float, a.scale.split(",")))
    BIG = [tuple(o * k for o, k in zip(off, sc)) for off in BIG]
    if a.probe:
        BIG = [(0, 0, 0, 0, 0)]
    check_targets(open_pose)
    for off in BIG:
        check_targets({j: open_pose[j] + o for j, o in zip(J5, off)})
    if a.check:
        arm = Arm(torque=False)
        print("arm now:", {j: round(v, 1) for j, v in arm.read().items()})
        print("open pose:", open_pose)
        print(f"{len(BIG)} poses, all inside limits; lift range {min(open_pose['shoulder_lift'] + o[1] for o in BIG):.0f}.."
              f"{max(open_pose['shoulder_lift'] + o[1] for o in BIG):.0f}")
        arm.robot.bus.disconnect(disable_torque=False)
        return

    os.makedirs(a.out, exist_ok=True)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    arm = connect_jump_free()
    rest = arm.read()
    print("rest pose:", {j: round(v, 1) for j, v in rest.items()}, flush=True)
    rec = []
    try:
        print("-> open pose", flush=True)
        glide(arm, open_pose, TRANSIT_SPEED)
        for i, off in enumerate(BIG):
            tgt = {j: open_pose[j] + o for j, o in zip(J5, off)}
            glide(arm, tgt, COLLECT_SPEED)
            time.sleep(0.8)
            q = arm.read()
            fresh_frame(time.time(), a.out, i)
            rec.append({"i": i, "q_deg": [q[j] for j in J5]})
            print(i, [round(q[j], 1) for j in J5], flush=True)
        print("-> back to the rest pose", flush=True)
    except (Abort, KeyboardInterrupt) as e:
        print("STOPPING:", repr(e) or "interrupted", "- returning to the rest pose", flush=True)
    finally:
        try:
            glide(arm, {j: rest[j] for j in J5}, TRANSIT_SPEED, check=False)
            print("at rest; torque off", flush=True)
        except Exception as e:                    # noqa: BLE001  (last resort: cut torque)
            print("could not return to rest:", repr(e), "- torque off, support the arm", flush=True)
        arm.close()
        json.dump({"rest": rest, "open_pose": open_pose, "poses": rec}, open(f"{a.out}/poses.json", "w"), indent=1)
        print("saved", a.out, flush=True)


if __name__ == "__main__":
    main()
