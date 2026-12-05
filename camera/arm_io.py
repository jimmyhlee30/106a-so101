"""Left SO-101 arm (the one with the wrist camera + tag 4) on the Jetson, LeRobot 0.5.x.

    ~/lerobot-env/bin/python arm_io.py read          # joint angles (deg), no torque change
Library: Arm().read(), Arm().move_to(dict, speed_deg_s). close() turns torque OFF (the user
needs to move the arm / cloth by hand between runs): support the arm when a script ends.
"""
import math
import sys
import time

from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

PORT = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B79082903-if00"   # "camera" arm
CALIB_ID = "so101_follower_1"
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
LIMITS = {"shoulder_pan": (-100, 100), "shoulder_lift": (-100, 100), "elbow_flex": (-100, 100),
          "wrist_flex": (-100, 100), "wrist_roll": (-160, 160), "gripper": (0, 100)}
HZ = 50


class Arm:
    def __init__(self, torque=True):
        cfg = SO101FollowerConfig(port=PORT, id=CALIB_ID, disable_torque_on_disconnect=False)
        self.robot = SO101Follower(cfg)
        if torque:
            self.robot.connect(calibrate=False)
        else:                                   # read-only: don't touch torque/config
            self.robot.bus.connect()

    def read(self):
        return dict(self.robot.bus.sync_read("Present_Position"))

    def move_to(self, target, speed=20.0):
        start = self.read()
        tgt = {j: min(max(target.get(j, start[j]), LIMITS[j][0]), LIMITS[j][1]) for j in JOINTS}
        dist = max(abs(tgt[j] - start[j]) for j in JOINTS if j != "gripper")
        steps = max(int(max(dist / speed, 0.5) * HZ), 1)
        for i in range(1, steps + 1):
            s = 0.5 - 0.5 * math.cos(math.pi * i / steps)
            self.robot.send_action({f"{j}.pos": start[j] + s * (tgt[j] - start[j]) for j in JOINTS})
            time.sleep(1 / HZ)
        time.sleep(0.4)
        return self.read()

    def close(self, hold=False):
        self.robot.bus.disconnect(disable_torque=not hold)


if __name__ == "__main__":
    if sys.argv[1:] == ["read"]:
        a = Arm(torque=False)
        print({j: round(v, 1) for j, v in a.read().items()})
        a.robot.bus.disconnect(disable_torque=False)
