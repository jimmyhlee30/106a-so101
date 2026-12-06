"""SO-101 follower arm driver (LeRobot) with optional gripper.

The gripper (motor 6) is detected automatically: if it answers, the arm runs with 6 motors;
if not, it runs with the 5 arm joints. Force it with --gripper on/off.

  python arm.py info         # port, which motors answer, calibration status
  python arm.py calibrate    # one-time calibration (5 or 6 motors, whatever is connected)
  python arm.py read         # torque off, live joint readout; move the arm by hand

Port is auto-detected (or set SO101_PORT / --port). With two arms plugged in, pick one by name:
--arm camera | no_camera (see arms.py). A known arm uses its name as its calibration id.
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
import time

from lerobot.motors import Motor, MotorNormMode, SerialMotorsBus
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

from arms import ARMS, arm_for_port, port_for_arm

ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
GRIPPER = "gripper"
GRIPPER_ID = 6
ID_WITH_GRIPPER = "my_follower"        # calibration ids for an arm not listed in arms.py
ID_WITHOUT_GRIPPER = "my_follower_5dof"


# --------------------------------------------------------------------------- port
def find_port(port: str | None = None, arm: str | None = None) -> str:
    """--port, then --arm (by name), then $SO101_PORT, then the single USB serial device found."""
    if port:
        return port
    if arm:
        found = port_for_arm(arm)
        if not found:
            sys.exit(f"Arm '{arm}' isn't plugged in (USB serial {ARMS[arm]} not found).")
        return found
    if os.environ.get("SO101_PORT"):
        return os.environ["SO101_PORT"]
    patterns = ["/dev/ttyACM*", "/dev/ttyUSB*", "/dev/tty.usbmodem*", "/dev/tty.usbserial*"]
    found = sorted({p for pat in patterns for p in glob.glob(pat)})
    if len(found) == 1:
        return found[0]
    if not found:
        sys.exit("No arm found. Plug in USB + power, or pass --port / set SO101_PORT.")
    sys.exit(f"Several serial ports found {found}: pass --arm {' / '.join(ARMS)} or --port.")


# --------------------------------------------------------------------------- probing
def ping_all(port: str) -> dict[int, int | None]:
    """Model number answered by each motor id 1..6 (None = no answer). Doesn't move anything."""
    motors = {f"m{i}": Motor(i, "sts3215", MotorNormMode.DEGREES) for i in range(1, 7)}
    bus = SerialMotorsBus(port=port, motors=motors)
    bus.connect(handshake=False)
    try:
        return {i: bus.ping(i, num_retry=2) for i in range(1, 7)}
    finally:
        bus.disconnect(disable_torque=False)


def gripper_present(port: str) -> bool:
    return ping_all(port)[GRIPPER_ID] is not None


# --------------------------------------------------------------------------- robot
class SO101Arm(SO101Follower):
    """LeRobot's SO-101 follower, optionally without the gripper motor, and with a jump-free start."""

    def __init__(self, config: SO101FollowerConfig, use_gripper: bool = True):
        super().__init__(config)
        self.has_gripper = use_gripper
        if not use_gripper:
            motors = {k: m for k, m in self.bus.motors.items() if k != GRIPPER}
            self.calibration = {k: c for k, c in self.calibration.items() if k != GRIPPER}
            self.bus = SerialMotorsBus(port=config.port, motors=motors, calibration=self.calibration)

    @property
    def joints(self) -> list[str]:
        return list(self.bus.motors)

    def configure(self) -> None:
        # Same as SOFollower.configure, plus: Goal_Position = Present_Position before torque comes
        # back on, so the arm doesn't jump to a stale goal when a script starts.
        with self.bus.torque_disabled():
            self.bus.configure_motors()
            for motor in self.bus.motors:
                self.bus.set_operating_mode("position", motor)
                self.bus.write("P_Coefficient", motor, self.config.position_p_coefficient)
                self.bus.write("I_Coefficient", motor, self.config.position_i_coefficient)
                self.bus.write("D_Coefficient", motor, self.config.position_d_coefficient)
                if motor == GRIPPER:  # LeRobot's limits to keep the gripper from burning out
                    self.bus.write("Max_Torque_Limit", motor, 500)
                    self.bus.write("Protection_Current", motor, 250)
                    self.bus.write("Overload_Torque", motor, 25)
            if self.bus.is_calibrated:
                self.bus.sync_write("Goal_Position", self.bus.sync_read("Present_Position"))


def make_arm(port: str | None = None, gripper: str = "auto", robot_id: str | None = None,
             max_relative_target: float | None = None, arm: str | None = None) -> SO101Arm:
    """Build (not yet connected) arm. gripper: 'auto' | 'on' | 'off'. arm: a name from arms.py."""
    port = find_port(port, arm)
    arm = arm or arm_for_port(port)
    if gripper == "auto":
        use = gripper_present(port)
        if not use:
            print("note: gripper (motor 6) not answering, running with 5 joints", file=sys.stderr)
    else:
        use = gripper == "on"
    if not robot_id:
        if arm and use:
            robot_id = arm  # a named arm's calibration id is its name
        else:
            robot_id = ID_WITH_GRIPPER if use else ID_WITHOUT_GRIPPER
    cfg = SO101FollowerConfig(port=port, id=robot_id, max_relative_target=max_relative_target)
    return SO101Arm(cfg, use_gripper=use)


def add_common_args(ap: argparse.ArgumentParser, suppress_defaults: bool = False) -> None:
    d = (lambda v: argparse.SUPPRESS) if suppress_defaults else (lambda v: v)
    ap.add_argument("--port", default=d(None), help="serial port (default: auto-detect)")
    ap.add_argument("--gripper", choices=["auto", "on", "off"], default=d("auto"))
    ap.add_argument("--arm", choices=list(ARMS), default=d(None),
                    help="which arm, by name (default: the only one plugged in)")
    ap.add_argument("--id", default=d(None),
                    help="calibration id (default: the arm's name; my_follower for an unlisted arm)")


# --------------------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["info", "calibrate", "read"])
    add_common_args(ap)
    a = ap.parse_args()

    if a.cmd == "info":
        port = find_port(a.port, a.arm)
        print("port:", port, f"(arm: {a.arm or arm_for_port(port) or 'not in arms.py'})")
        names = ARM_JOINTS + [GRIPPER]
        for i, model in ping_all(port).items():
            print(f"  motor {i} ({names[i - 1]:13s}): {'OK' if model is not None else 'NO ANSWER'}")
        robot = make_arm(port, a.gripper, a.id, arm=a.arm)
        print("calibration file:", robot.calibration_fpath,
              "(found)" if robot.calibration_fpath.is_file() else "(missing: run calibrate)")
        return

    robot = make_arm(a.port, a.gripper, a.id, arm=a.arm)
    robot.connect(calibrate=False)
    try:
        if a.cmd == "calibrate":
            robot.calibrate()
        else:
            if not robot.is_calibrated:
                print("Not calibrated for these motors yet: run  python arm.py calibrate")
                return
            robot.bus.disable_torque()
            print(f"Torque off ({len(robot.joints)} motors). Move the arm by hand. Ctrl-C to stop.")
            while True:
                obs = robot.get_observation()
                line = "  ".join(f"{k.removesuffix('.pos')[:8]}={v:6.1f}" for k, v in obs.items())
                print("\r" + line, end="", flush=True)
                time.sleep(0.05)
    except KeyboardInterrupt:
        print()
    finally:
        robot.disconnect()


if __name__ == "__main__":
    main()
