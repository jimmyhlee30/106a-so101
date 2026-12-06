"""Move the SO-101. Arm angles in degrees (0 = middle of each joint's calibrated range);
gripper in 0-100 (% of its calibrated range). Gripper is used only if it's connected.

  python move.py demo                       # every joint one by one, then all together, then back
  python move.py joint elbow_flex 15        # move one joint by +15 deg
  python move.py pose 0 0 0 0 0 [50]        # absolute pose: pan lift elbow wflex wroll [gripper]
  python move.py home                      # return to the pose from the first calibration prompt
  python move.py pedal --angle ANGLE       # hold pedal down, then return home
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
    "wrist_flex": (-90, 90),
    "wrist_roll": (-150, 150),
    GRIPPER: (2, 98),
}
AMP = {  # demo swing per joint
    "shoulder_pan": 40, "shoulder_lift": 25, "elbow_flex": 30, "wrist_flex": 30, "wrist_roll": 60,
    GRIPPER: 35,
}
HZ = 50
PEDAL_JOINTS = ["shoulder_pan", "shoulder_lift"]
PEDAL_POSITION_TOLERANCE = 1.0  # degrees


def clamp(j, v, limits=LIMITS):
    lo, hi = limits[j]
    return max(lo, min(hi, v))


def read(robot):
    obs = robot.get_observation()
    return {j: obs[f"{j}.pos"] for j in robot.joints}


def fmt(pose):
    return "  ".join(f"{j}={v:6.1f}" for j, v in pose.items())


def calibration_home(robot, joints):
    target = {}
    for joint in joints:
        calibration = robot.calibration[joint]
        encoder_max = robot.bus.resolution(robot.bus.motors[joint].model) - 1
        # LeRobot sets the position at the first calibration prompt to half an encoder turn.
        home_tick = encoder_max // 2
        if not calibration.range_min <= home_tick <= calibration.range_max:
            raise SystemExit(f"{joint}: calibration home is outside the recorded range. Recalibrate.")
        midpoint = (calibration.range_min + calibration.range_max) / 2
        target[joint] = (home_tick - midpoint) * 360 / encoder_max
        if target[joint] != clamp(joint, target[joint]):
            raise SystemExit(f"{joint}: calibration home is outside the software joint limits.")
    return target


def move_to(robot, target, speed, *, limits=LIMITS, minimum_seconds=0.3):
    """Smooth (cosine-eased) move of all joints from the current pose to `target`, arriving together."""
    start = read(robot)
    target = {j: clamp(j, target.get(j, start[j]), limits) for j in robot.joints}
    dist = max(abs(target[j] - start[j]) for j in robot.joints)
    steps = max(int(max(dist / speed, minimum_seconds) * HZ), 1)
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


def hold_pedal(robot, home, angle, speed, hold_seconds, shoulder_range):
    down = {**home, "shoulder_lift": angle}
    pedal_limits = {**LIMITS, "shoulder_lift": shoulder_range}
    move_to(robot, down, speed, limits=pedal_limits)
    actual = read(robot)
    if any(abs(actual[joint] - target) > PEDAL_POSITION_TOLERANCE
           for joint, target in down.items()):
        move_to(robot, home, speed)
        raise SystemExit("The arm did not reach the pedal pose. Check clearance and the angle.")
    try:
        if hold_seconds is None:
            input("Holding pedal down. Press Enter to release and return home.")
        else:
            print(f"Holding pedal down for {hold_seconds:g} seconds.", flush=True)
            time.sleep(hold_seconds)
    except EOFError:
        move_to(robot, home, speed)
        raise SystemExit("Input closed. Use --hold-seconds for a timed hold.")
    move_to(robot, home, speed)


def cycle_pedal(robot, home, angle, release_angle, speed, hold_seconds, shoulder_range):
    limits = {**LIMITS, "shoulder_lift": shoulder_range}
    released = {**home, "shoulder_lift": release_angle}
    pressed = {**home, "shoulder_lift": angle}
    move_to(robot, released, speed, limits=limits)
    while True:
        if abs(read(robot)["shoulder_lift"] - release_angle) > PEDAL_POSITION_TOLERANCE:
            raise SystemExit("The arm did not reach the release angle. Check that the pedal is up.")
        if hold_seconds is None:
            try:
                if input("Pedal released. Press Enter to press it, or q to quit: ").strip().lower() == "q":
                    return
            except EOFError:
                return
        move_to(robot, pressed, speed, limits=limits, minimum_seconds=1.0)
        actual = read(robot)["shoulder_lift"]
        if abs(actual - angle) > PEDAL_POSITION_TOLERANCE:
            print(f"Shoulder is at {actual:.1f}° with a {angle:g}° target. Keeping torque on.", flush=True)
        try:
            if hold_seconds is None:
                input("Holding pedal down. Press Enter to release.")
            else:
                time.sleep(hold_seconds)
        except EOFError:
            move_to(robot, released, speed, limits=limits, minimum_seconds=1.0)
            return
        move_to(robot, released, speed, limits=limits, minimum_seconds=1.0)
        if hold_seconds is not None:
            return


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
    sub.add_parser("home", parents=[sub_common], help="return to the pose from the first calibration prompt")
    pedal = sub.add_parser("pedal", parents=[sub_common], help="press and hold the sewing machine pedal")
    pedal.add_argument("--angle", type=float, required=True, help="absolute shoulder_lift angle from arm.py read")
    pedal.add_argument("--release-angle", type=float,
                       help="nearby shoulder angle that fully releases the pedal")
    pedal.add_argument("--hold-seconds", type=float, help="hold duration before release (default: wait for Enter)")
    pj = sub.add_parser("joint", parents=[sub_common])
    pj.add_argument("name", choices=ARM_JOINTS + [GRIPPER])
    pj.add_argument("delta", type=float)
    pp = sub.add_parser("pose", parents=[sub_common])
    pp.add_argument("angles", type=float, nargs="+",
                    help="one angle for each selected arm joint, followed by optional gripper")
    pg = sub.add_parser("gripper", parents=[sub_common])
    pg.add_argument("value", type=float, help="0-100")
    return ap


def main():
    a = build_parser().parse_args()

    if a.cmd == "pedal":
        if not math.isfinite(a.speed) or a.speed <= 0:
            raise SystemExit("--speed must be a positive finite number.")
        if not math.isfinite(a.angle):
            raise SystemExit("--angle must be a finite shoulder_lift angle.")
        if a.hold_seconds is not None and (not math.isfinite(a.hold_seconds) or a.hold_seconds <= 0):
            raise SystemExit("--hold-seconds must be a positive finite number.")

    # max_relative_target: driver-level guard, no single command may jump more than 5 deg
    robot = make_arm(a.port, a.gripper, a.id, max_relative_target=5.0, skip_wrist=a.skip_wrist,
                     skip_shoulder=a.skip_shoulder, skip_elbow=a.skip_elbow)
    arm_joints = [joint for joint in robot.joints if joint != GRIPPER]
    if a.cmd == "pedal" and robot.joints != PEDAL_JOINTS:
        raise SystemExit("Use pedal with --skip-wrist --skip-elbow --gripper off.")
    needs_gripper = a.cmd == "gripper" or (a.cmd == "joint" and a.name == GRIPPER)
    if a.cmd == "pose":
        if len(a.angles) not in (len(arm_joints), len(arm_joints) + 1):
            raise SystemExit(f"pose needs {len(arm_joints)} arm angles, plus an optional gripper value.")
        needs_gripper = len(a.angles) > len(arm_joints)
    if needs_gripper and not robot.has_gripper:
        raise SystemExit("Gripper is unavailable with the selected options.")
    if a.cmd == "joint" and a.name not in robot.joints:
        raise SystemExit(f"Joint {a.name} is excluded by the selected options.")

    robot.bus.connect()
    try:
        if not robot.is_calibrated:
            if robot.calibration_fpath.is_file():
                raise SystemExit(f"Motor calibration differs from {robot.calibration_fpath}. "
                                 "Run arm.py calibrate with the same options before moving.")
            raise SystemExit(f"Calibration file missing: {robot.calibration_fpath}. "
                             "Run arm.py calibrate with the same options before moving.")
        home_target = calibration_home(robot, arm_joints) if a.cmd in ("home", "pedal") else None
        if a.cmd == "pedal":
            calibration = robot.calibration["shoulder_lift"]
            encoder_max = robot.bus.resolution(robot.bus.motors["shoulder_lift"].model) - 1
            half_range = (calibration.range_max - calibration.range_min) * 180 / encoder_max
            if abs(a.angle) > half_range:
                raise SystemExit(f"--angle is outside the calibrated shoulder_lift range "
                                 f"({-half_range:.2f}° to {half_range:.2f}°).")
            start_joints = arm_joints
            if a.release_angle is not None:
                if not math.isfinite(a.release_angle) or abs(a.release_angle) > half_range:
                    raise SystemExit("--release-angle is outside the calibrated shoulder_lift range.")
                upright_angle = home_target["shoulder_lift"]
                if not min(upright_angle, a.angle) <= a.release_angle <= max(upright_angle, a.angle) or (
                    a.release_angle == a.angle
                ):
                    raise SystemExit("--release-angle must be between upright and the press angle.")
                start_joints = ["shoulder_pan"]
            current = read(robot)
            if any(abs(current[joint] - home_target[joint]) > PEDAL_POSITION_TOLERANCE
                   for joint in start_joints):
                raise SystemExit("Start with the arm at calibration home. Run move.py home with the same options.")
        robot.configure()
        home = read(robot)
        print("start:", fmt(home))
        if a.cmd == "joint":
            move_to(robot, {a.name: home[a.name] + a.delta}, a.speed)
        elif a.cmd == "pose":
            move_to(robot, dict(zip(arm_joints + [GRIPPER], a.angles)), a.speed)
        elif a.cmd == "home":
            move_to(robot, home_target, a.speed)
        elif a.cmd == "pedal":
            if a.release_angle is None:
                hold_pedal(robot, home_target, a.angle, a.speed, a.hold_seconds, (-half_range, half_range))
            else:
                cycle_pedal(robot, home_target, a.angle, a.release_angle, a.speed,
                            a.hold_seconds, (-half_range, half_range))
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
