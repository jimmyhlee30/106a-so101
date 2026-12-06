"""Move the SO-101. Arm angles in degrees (0 = middle of each joint's calibrated range);
gripper in 0-100 (% of its calibrated range). Gripper is used only if it's connected.

  python move.py demo                       # every joint one by one, then all together, then back
  python move.py joint elbow_flex 15        # move one joint by +15 deg
  python move.py pose 0 0 0 0 0 [50]        # absolute pose: pan lift elbow wflex wroll [gripper]
  python move.py gripper 80                 # set gripper (0-100)
  python move.py demo --speed 15            # deg/s (default 30); also --port, --gripper on|off

Ctrl-C stops motion immediately. When the script ends torque turns off and the arm goes limp:
keep a hand near it the first few times.
"""

from __future__ import annotations

import argparse
import math
import time

from arm import ARM_JOINTS, GRIPPER, add_common_args, make_arm

LIMITS = {  # conservative software limits (deg; gripper in %)
    "shoulder_pan": (-100, 100),
    "shoulder_lift": (-95, 95),
    "elbow_flex": (-90, 90),
    "wrist_flex": (-103, 103),   # calibrated span is ~206 deg; the cloth approach pose sits at -102.5
    "wrist_roll": (-178, 178),   # full-turn joint; the cloth pose sits at +172
    GRIPPER: (0, 98),            # 0 = fully shut: squeezes thin cloth (gripper force is capped by LeRobot)
}
AMP = {  # demo swing per joint
    "shoulder_pan": 40, "shoulder_lift": 25, "elbow_flex": 30, "wrist_flex": 30, "wrist_roll": 60,
    GRIPPER: 35,
}
HZ = 50


def clamp(j, v):
    lo, hi = LIMITS[j]
    return max(lo, min(hi, v))


def read(robot):
    obs = robot.get_observation()
    return {j: obs[f"{j}.pos"] for j in robot.joints}


def fmt(pose):
    return "  ".join(f"{j}={v:6.1f}" for j, v in pose.items())


def move_to(robot, target, speed):
    """Smooth (cosine-eased) move of all joints from the current pose to `target`, arriving together."""
    start = read(robot)
    # Joints not named in `target` stay exactly where they are, even if that is outside LIMITS
    # (e.g. the folded rest pose); only joints we are asked to move are clamped.
    target = {j: clamp(j, target[j]) if j in target else start[j] for j in robot.joints}
    dist = max(abs(target[j] - start[j]) for j in robot.joints)
    steps = max(int(max(dist / speed, 0.3) * HZ), 1)
    for i in range(1, steps + 1):
        s = 0.5 - 0.5 * math.cos(math.pi * i / steps)
        robot.send_action({f"{j}.pos": start[j] + s * (target[j] - start[j]) for j in robot.joints})
        time.sleep(1 / HZ)
    time.sleep(0.3)
    print(fmt(read(robot)))


def safe_center(j, v, amp):
    """Shift a joint's center so center +/- amp stays inside the software limits."""
    lo, hi = LIMITS[j]
    return max(lo + amp, min(hi - amp, v))


def demo(robot, home, speed):
    J = robot.joints
    center = {j: safe_center(j, home[j], AMP[j]) for j in J}

    print("1) safe center pose")
    move_to(robot, center, speed)

    print("2) each joint, one at a time")
    for j in J:
        print(f"   {j}")
        for sign in (+1, -1):
            move_to(robot, {**center, j: center[j] + sign * AMP[j]}, speed)
        move_to(robot, center, speed)

    print("3) all joints together")
    signs = [(+1, +1, -1, +1, +1, +1), (-1, -1, +1, -1, -1, -1), (+1, -1, -1, -1, +1, -1), (-1, +1, +1, +1, -1, +1)]
    order = ARM_JOINTS + [GRIPPER]
    for c in signs:
        sgn = dict(zip(order, c))
        move_to(robot, {j: center[j] + 0.7 * sgn[j] * AMP[j] for j in J}, speed)
    move_to(robot, center, speed)

    print("4) smooth wave, all joints at once")
    amp = {j: 0.6 * AMP[j] for j in J}
    w = speed / max(amp.values())  # peak joint speed <= --speed
    phase = {j: 0.5 * k for k, j in enumerate(order)}
    wave = lambda j, t: clamp(j, center[j] + amp[j] * math.sin(w * t + phase[j]))  # noqa: E731
    move_to(robot, {j: wave(j, 0.0) for j in J}, speed)  # glide to the wave's start point
    t_end = 2 * (2 * math.pi / w)  # two full cycles
    t0 = time.time()
    while (t := time.time() - t0) < t_end:
        robot.send_action({f"{j}.pos": wave(j, t) for j in J})
        time.sleep(1 / HZ)

    print("5) back to start")
    move_to(robot, home, speed)


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--speed", type=float, default=30.0, help="deg/s (gripper: %%/s)")
    add_common_args(ap)
    # subcommands accept the same options, without defaults so they don't override earlier ones
    sub_common = argparse.ArgumentParser(add_help=False, argument_default=argparse.SUPPRESS)
    sub_common.add_argument("--speed", type=float)
    add_common_args(sub_common, suppress_defaults=True)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("demo", parents=[sub_common])
    pj = sub.add_parser("joint", parents=[sub_common])
    pj.add_argument("name", choices=ARM_JOINTS + [GRIPPER])
    pj.add_argument("delta", type=float)
    pp = sub.add_parser("pose", parents=[sub_common])
    pp.add_argument("angles", type=float, nargs="+", help="5 arm angles, optional 6th = gripper")
    pg = sub.add_parser("gripper", parents=[sub_common])
    pg.add_argument("value", type=float, help="0-100")
    return ap


def main():
    a = build_parser().parse_args()

    # max_relative_target: driver-level guard, no single command may jump more than 5 deg
    robot = make_arm(a.port, a.gripper, a.id, max_relative_target=5.0)
    needs_gripper = a.cmd == "gripper" or (a.cmd == "joint" and a.name == GRIPPER) or (
        a.cmd == "pose" and len(a.angles) == 6)
    if needs_gripper and not robot.has_gripper:
        raise SystemExit("Gripper isn't connected (motor 6 not answering).")
    if a.cmd == "pose" and len(a.angles) not in (5, 6):
        raise SystemExit("pose needs 5 arm angles, plus an optional 6th for the gripper.")

    robot.connect(calibrate=False)
    if not robot.is_calibrated:
        robot.disconnect()
        raise SystemExit(f"Not calibrated for these {len(robot.joints)} motors: run  python arm.py calibrate")

    try:
        home = read(robot)
        print("start:", fmt(home))
        if a.cmd == "joint":
            move_to(robot, {a.name: home[a.name] + a.delta}, a.speed)
        elif a.cmd == "pose":
            move_to(robot, dict(zip(ARM_JOINTS + [GRIPPER], a.angles)), a.speed)
        elif a.cmd == "gripper":
            move_to(robot, {GRIPPER: a.value}, a.speed)
        else:
            demo(robot, home, a.speed)
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        robot.disconnect()  # torque off


if __name__ == "__main__":
    main()
