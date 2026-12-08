"""Start at full press, then tune the sewing pedal by backing off in degrees."""

import argparse
import math
import time

from arm import make_arm
from move import HZ, PEDAL_POSITION_TOLERANCE, calibration_home, read


def ramp(robot, base, angle, duration):
    """Schedule shoulder setpoints by elapsed time, including serial I/O time."""
    start = read(robot)["shoulder_lift"]
    started = time.monotonic()
    steps = max(1, math.ceil(duration * HZ))
    for step in range(1, steps + 1):
        deadline = started + duration * step / steps
        time.sleep(max(0.0, deadline - time.monotonic()))
        fraction = 1.0 if step == steps else min(1.0, (time.monotonic() - started) / duration)
        eased = (1 - math.cos(math.pi * fraction)) / 2
        robot.send_action({
            "shoulder_pan.pos": base,
            "shoulder_lift.pos": start + (angle - start) * eased,
        })
        if fraction == 1.0:
            break
    actual = read(robot)["shoulder_lift"]
    print(f"Shoulder target {angle:.2f}°, measured {actual:.2f}°", flush=True)
    return actual


def tune(robot, base, full_press, release, stroke_seconds):
    # The initial approach from upright moves at a gentle rate.
    current = read(robot)["shoulder_lift"]
    actual = ramp(robot, base, release, max(0.3, abs(current - release) / 10))
    if abs(actual - release) > PEDAL_POSITION_TOLERANCE:
        raise SystemExit("The shoulder did not reach the release angle. Check that the pedal is up.")

    angle = full_press
    seconds_per_degree = stroke_seconds / abs(full_press - release)
    try:
        input("At release. Press Enter to start at full press.")
        ramp(robot, base, angle, stroke_seconds)
        while True:
            command = input(f"Target {angle:.2f}°. Enter a new angle, r to release, or q to release and quit: ")
            command = command.strip().lower()
            if command == "q":
                break
            if command == "r":
                next_angle = release
            else:
                try:
                    next_angle = float(command)
                except ValueError:
                    print("Enter a shoulder angle in degrees, r, or q.")
                    continue
            if not min(release, full_press) <= next_angle <= max(release, full_press):
                print(f"Use an angle between {release:g}° and {full_press:g}°.")
                continue
            ramp(robot, base, next_angle, max(0.3, abs(next_angle - angle) * seconds_per_degree))
            angle = next_angle
    except EOFError:
        pass
    actual = ramp(robot, base, release, max(0.3, abs(angle - release) * seconds_per_degree))
    if abs(actual - release) > PEDAL_POSITION_TOLERANCE:
        raise SystemExit("The shoulder did not reach the release angle. Check that the pedal is up.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-press", type=float, default=95.02, help="starting shoulder angle (default: 95.02)")
    parser.add_argument("--release-angle", type=float, default=80, help="fully released shoulder angle (default: 80)")
    parser.add_argument("--stroke-seconds", type=float, default=1.6,
                        help="time for a full press or release (default: 1.6)")
    parser.add_argument("--port", help="serial port (default: auto-detect)")
    args = parser.parse_args()

    if not math.isfinite(args.stroke_seconds) or args.stroke_seconds <= 0:
        parser.error("--stroke-seconds must be positive and finite")

    robot = make_arm(port=args.port, gripper="off", skip_wrist=True, skip_elbow=True, max_relative_target=5.0)
    robot.bus.connect()
    try:
        if not robot.is_calibrated:
            raise SystemExit(f"Motor calibration must match {robot.calibration_fpath}.")
        home = calibration_home(robot, robot.joints)
        shoulder = robot.calibration["shoulder_lift"]
        encoder_max = robot.bus.resolution(robot.bus.motors["shoulder_lift"].model) - 1
        half_range = (shoulder.range_max - shoulder.range_min) * 180 / encoder_max
        if not all(-half_range <= angle <= half_range for angle in (args.full_press, args.release_angle)):
            parser.error(f"shoulder angles must be within {-half_range:.2f}° to {half_range:.2f}°")
        if args.release_angle == args.full_press or not (
            min(home["shoulder_lift"], args.full_press)
            <= args.release_angle
            <= max(home["shoulder_lift"], args.full_press)
        ):
            parser.error("--release-angle must be between upright and --full-press")
        base = home["shoulder_pan"]
        if abs(read(robot)["shoulder_pan"] - base) > PEDAL_POSITION_TOLERANCE:
            raise SystemExit("Set shoulder_pan to calibration home before tuning the pedal.")
        robot.configure()
        tune(robot, base, args.full_press, args.release_angle, args.stroke_seconds)
    except KeyboardInterrupt:
        print("\nStopped. Check that the pedal is released.")
    finally:
        robot.disconnect()


if __name__ == "__main__":
    main()
