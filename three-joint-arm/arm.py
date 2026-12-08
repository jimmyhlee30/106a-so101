"""SO-101 follower arm driver (LeRobot) with optional gripper.

The gripper (motor 6) is detected automatically: if it answers, the arm runs with 6 motors;
if not, it runs with the 5 arm joints. Force it with --gripper on/off.

  python arm.py info         # port, which motors answer, calibration status
  python arm.py calibrate    # one-time calibration for the selected motors
  python arm.py read         # torque off, live joint readout; move the arm by hand

Use --skip-wrist when motors 4 and 5 are intentionally disconnected.
Port is auto-detected (or set SO101_PORT / --port).
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
import time
from pathlib import Path

from lerobot.motors import Motor, MotorNormMode, SerialMotorsBus
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
GRIPPER = "gripper"
GRIPPER_ID = 6
WRIST_JOINTS = {"wrist_flex", "wrist_roll"}
ID_WITH_GRIPPER = "my_follower"        # calibration file names
ID_WITHOUT_GRIPPER = "my_follower_5dof"


# --------------------------------------------------------------------------- port
def find_port(port: str | None = None) -> str:
    """--port, then $SO101_PORT, then the single USB serial device found."""
    if port:
        return port
    if os.environ.get("SO101_PORT"):
        return os.environ["SO101_PORT"]
    patterns = ["/dev/ttyACM*", "/dev/ttyUSB*", "/dev/cu.usbmodem*", "/dev/cu.usbserial*"]
    found = sorted({p for pat in patterns for p in glob.glob(pat)})
    if len(found) == 1:
        return found[0]
    if not found:
        sys.exit("No arm found. Plug in USB + power, or pass --port / set SO101_PORT.")
    sys.exit(f"Several serial ports found {found}: pass --port or set SO101_PORT.")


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

    def __init__(self, config: SO101FollowerConfig, use_gripper: bool = True,
                 skip_wrist: bool = False, skip_shoulder: bool = False, skip_elbow: bool = False):
        super().__init__(config)
        self.has_gripper = use_gripper
        excluded = set(WRIST_JOINTS) if skip_wrist else set()
        if skip_shoulder:
            excluded.add("shoulder_lift")
        if skip_elbow:
            excluded.add("elbow_flex")
        if not use_gripper:
            excluded.add(GRIPPER)
        if excluded:
            motors = {k: m for k, m in self.bus.motors.items() if k not in excluded}
            self.calibration = {k: c for k, c in self.calibration.items() if k in motors}
            self.bus = SerialMotorsBus(port=config.port, motors=motors, calibration=self.calibration)

    @property
    def joints(self) -> list[str]:
        return list(self.bus.motors)

    def calibrate(self) -> None:
        if "wrist_roll" in self.joints:
            super().calibrate()
            return
        if self._keep_calibration_file(self.bus):
            self.verify_calibration_write()
            return
        print("Calibrating:", ", ".join(self.joints))
        self.calibration = self.bus.record_calibration("position", full_turn_motors=[])
        self.bus.write_calibration(self.calibration)
        self.verify_calibration_write()
        self._save_calibration()
        print("Calibration saved to", self.calibration_fpath)

    def verify_calibration_write(self) -> None:
        if not self.bus.is_calibrated:
            raise SystemExit("The motors did not retain the calibration values. Check the connection and retry.")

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
             max_relative_target: float | None = None, *, skip_wrist: bool = False,
             skip_shoulder: bool = False, skip_elbow: bool = False,
             detected: dict[int, int | None] | None = None) -> SO101Arm:
    """Build (not yet connected) arm. gripper: 'auto' | 'on' | 'off'."""
    port = find_port(port)
    if gripper == "auto":
        use = gripper_present(port) if detected is None else detected[GRIPPER_ID] is not None
        if not use:
            print("note: gripper (motor 6) not answering, running without it", file=sys.stderr)
    else:
        use = gripper == "on"
    default_id = ID_WITH_GRIPPER if use else ID_WITHOUT_GRIPPER
    if skip_wrist:
        default_id = "my_follower_3dof_gripper" if use else "my_follower_3dof"
    if skip_shoulder:
        default_id += "_without_shoulder_lift"
    if skip_elbow:
        default_id += "_without_elbow_flex"
    robot_id = robot_id or default_id
    cfg = SO101FollowerConfig(
        port=port,
        id=robot_id,
        max_relative_target=max_relative_target,
        calibration_dir=Path(__file__).resolve().parent / "calibration",
    )
    return SO101Arm(cfg, use_gripper=use, skip_wrist=skip_wrist, skip_shoulder=skip_shoulder, skip_elbow=skip_elbow)


def add_common_args(ap: argparse.ArgumentParser, suppress_defaults: bool = False) -> None:
    d = (lambda v: argparse.SUPPRESS) if suppress_defaults else (lambda v: v)
    ap.add_argument("--port", default=d(None), help="serial port (default: auto-detect)")
    ap.add_argument("--gripper", choices=["auto", "on", "off"], default=d("auto"))
    ap.add_argument("--skip-wrist", action="store_true", default=d(False),
                    help="exclude wrist_flex and wrist_roll (motors 4 and 5)")
    ap.add_argument("--skip-shoulder", action="store_true", default=d(False),
                    help="exclude shoulder_lift (motor 2), keeping shoulder_pan (motor 1)")
    ap.add_argument("--skip-elbow", action="store_true", default=d(False),
                    help="exclude elbow_flex (motor 3)")
    ap.add_argument("--id", default=d(None), help="calibration id (default depends on selected motors)")


# --------------------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["info", "calibrate", "read"])
    add_common_args(ap)
    a = ap.parse_args()

    if a.cmd == "info":
        port = find_port(a.port)
        print("port:", port)
        names = ARM_JOINTS + [GRIPPER]
        detected = ping_all(port)
        for i, model in detected.items():
            print(f"  motor {i} ({names[i - 1]:13s}): {'OK' if model is not None else 'NO ANSWER'}")
        robot = make_arm(port, a.gripper, a.id, skip_wrist=a.skip_wrist,
                         skip_shoulder=a.skip_shoulder, skip_elbow=a.skip_elbow, detected=detected)
        print("selected joints:", ", ".join(robot.joints))
        print("calibration file:", robot.calibration_fpath,
              "(found)" if robot.calibration_fpath.is_file() else "(missing: run calibrate)")
        return

    robot = make_arm(a.port, a.gripper, a.id, skip_wrist=a.skip_wrist,
                     skip_shoulder=a.skip_shoulder, skip_elbow=a.skip_elbow)
    robot.bus.connect()
    try:
        if a.cmd == "calibrate":
            robot.calibrate()
        else:
            robot.bus.disable_torque()
            if not robot.is_calibrated:
                print("Not calibrated for these motors yet: run arm.py calibrate with the same options.")
                return
            print(f"Torque off ({len(robot.joints)} motors). Move the arm by hand. Ctrl-C to stop.")
            while True:
                obs = robot.get_observation()
                line = "  ".join(f"{k.removesuffix('.pos')}={v:6.1f}" for k, v in obs.items())
                print("\r" + line, end="", flush=True)
                time.sleep(0.05)
    except KeyboardInterrupt:
        print()
    finally:
        robot.disconnect()


if __name__ == "__main__":
    main()
