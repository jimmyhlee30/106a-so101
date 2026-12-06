"""Pick something up at a spot you teach by hand.

  python grip.py teach               # torque off: move the arm by hand, press ENTER to record poses
  python grip.py teach --only lift   # re-record just one pose, keep the others
  python grip.py run [--speed 15]    # replay: approach (open) -> descend -> close -> lift
  python grip.py show                # print the saved poses

teach records three poses into grip_poses.json:
  approach: gripper OPEN, next to / above the object
  grasp:    gripper OPEN, around the object (just before closing)
  lift:     where to carry it after closing (e.g. straight up from grasp); gripper value ignored
run goes to approach, moves in to grasp, closes the gripper, then moves to lift
(back to approach if no lift pose was taught), and HOLDS there until you press ENTER.
Ctrl-C stops motion. When the script ends torque turns off and the arm goes limp: support it.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import move
from arm import GRIPPER, add_common_args, make_arm
from arms import ARMS

POSES_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "grip_poses.json")
CLOSED = 0.0          # gripper % target when closing on the object (thin cloth: command fully shut to squeeze)
FAR_DEG = 45.0        # ask before starting if the arm is farther than this from the approach pose
GRIP_P = 32           # gripper position gain while gripping (LeRobot default 16). Thin cloth leaves only a
                      # small position error when the jaw is shut, so a higher gain squeezes harder. LeRobot's
                      # gripper torque cap (50%) and overload protection stay in place.


def set_grip_strength(robot, p=GRIP_P):
    """The gain lives in the motor's EEPROM area, which only accepts writes with that motor's torque off.
    Only the gripper goes limp, for a moment, before anything moves. LeRobot resets it on the next connect."""
    robot.bus.disable_torque(GRIPPER)
    try:
        robot.bus.write("P_Coefficient", GRIPPER, int(p))
    finally:
        robot.bus.enable_torque(GRIPPER)


def run_grip(robot, poses, speed, closed=CLOSED, pause=0.6):
    """approach -> descend -> close -> lift. Every step is capped by move.move_to (<= speed deg/s)."""
    approach, grasp = poses["approach"], poses["grasp"]
    print("1) to approach")
    move.move_to(robot, approach, speed)
    print("2) descend")
    # stay as open as at approach while descending, even if the grasp pose was taught with the jaw shut
    move.move_to(robot, {**grasp, GRIPPER: approach[GRIPPER]}, speed)
    time.sleep(pause)
    print("3) close gripper")
    move.move_to(robot, {GRIPPER: closed}, max(speed, 20.0))
    time.sleep(pause)
    print("4) lift")
    # keep the gripper closed while lifting (to the taught lift pose, else back to approach)
    move.move_to(robot, {**poses.get("lift", approach), GRIPPER: closed}, speed)


def outside_limits(pose):
    return [j for j, v in pose.items() if j in move.LIMITS and not move.LIMITS[j][0] <= v <= move.LIMITS[j][1]]


STEPS = (("approach", "Put the OPEN gripper next to / above the object"),
         ("grasp", "Move in so the OPEN gripper surrounds the object"),
         ("lift", "Raise the hand from the grasp spot to where it should carry the object (e.g. straight up)"))


def teach(robot, path=POSES_FILE, only=None):
    robot.bus.disable_torque()
    poses = load_poses(path) if only and os.path.isfile(path) else {}
    print("Torque OFF: move the arm by hand. Ctrl-C to abort.")
    for name, msg in STEPS:
        if only and name not in only:
            continue
        input(f"\n{msg}, then press ENTER to record '{name}'... ")
        poses[name] = move.read(robot)
        print("  recorded:", move.fmt(poses[name]))
        bad = outside_limits(poses[name])
        if bad:
            print(f"  WARNING: {bad} outside move.LIMITS; run would clamp them. Widen LIMITS or re-teach.")
    with open(path, "w") as f:
        json.dump(poses, f, indent=2)
    print(f"\nsaved {path}")


def poses_file_for(arm_name):
    """Each named arm (arms.py) keeps its own taught poses: grip_poses_<name>.json."""
    if arm_name in ARMS:
        return os.path.join(os.path.dirname(POSES_FILE), f"grip_poses_{arm_name}.json")
    return POSES_FILE


def load_poses(path=POSES_FILE):
    if not os.path.isfile(path):
        raise SystemExit(f"No poses in {path} yet: run  python grip.py teach")
    with open(path) as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["teach", "run", "show"])
    ap.add_argument("--speed", type=float, default=15.0, help="deg/s (gripper: %%/s)")
    ap.add_argument("--only", nargs="+", choices=[n for n, _ in STEPS], help="teach: re-record just these poses")
    ap.add_argument("--poses", default=None,
                    help="poses file (default: grip_poses_<arm>.json for a named arm, else grip_poses.json)")
    ap.add_argument("--grip-p", type=int, default=GRIP_P, help="gripper gain while gripping (default %(default)s; LeRobot's is 16)")
    add_common_args(ap)
    a = ap.parse_args()

    if a.cmd == "show":
        for k, v in load_poses(a.poses or poses_file_for(a.arm)).items():
            print(f"{k:9s}", move.fmt(v))
        return

    robot = make_arm(a.port, a.gripper, a.id, max_relative_target=5.0, arm=getattr(a, "arm", None))
    a.poses = a.poses or poses_file_for(robot.config.id)
    print("poses file:", os.path.basename(a.poses))
    if not robot.has_gripper:
        raise SystemExit("Gripper isn't connected (motor 6 not answering).")
    robot.connect(calibrate=False)
    if not robot.is_calibrated:
        robot.disconnect()
        raise SystemExit("Not calibrated: run  python arm.py calibrate")
    try:
        if a.cmd == "teach":
            teach(robot, a.poses, a.only)
        else:
            poses = load_poses(a.poses)
            far = max(abs(poses["approach"][j] - v) for j, v in move.read(robot).items())
            print("approach:", move.fmt(poses["approach"]))
            print(f"arm is up to {far:.0f} deg from the approach pose")
            if far > FAR_DEG:
                input(f"That's a big first move (> {FAR_DEG:.0f} deg). Clear the path, then ENTER to go (Ctrl-C to cancel)... ")
            else:
                input("Support the arm and keep the path clear. ENTER to start (Ctrl-C to cancel)... ")
            set_grip_strength(robot, a.grip_p)
            run_grip(robot, poses, a.speed)
            g = {r: robot.bus.read(r, GRIPPER, normalize=False, num_retry=2)
                 for r in ("Present_Position", "Present_Load", "Status")}
            print(f"\ngripper: {move.read(robot)[GRIPPER]:.1f}% open, squeeze load {abs(g['Present_Load'])} "
                  f"(cap 500), status {g['Status']}")
            print("Holding the cloth in place (motors on).")
            input("Support the arm, then press ENTER to go limp (Ctrl-C does the same)... ")
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        robot.disconnect()  # torque off


if __name__ == "__main__":
    main()
