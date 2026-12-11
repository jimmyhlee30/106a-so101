"""SO-101 arms on the Jetson, LeRobot 0.5.x. Left arm (wrist camera + tag 4) by default;
ARM=right picks the right arm (tag 3) for this module and everything importing it.

    [ARM=right] ~/lerobot-env/bin/python arm_io.py read          # joint angles (deg), no torque change
Library: Arm().read(), Arm().move_to(dict, speed_deg_s). close() turns torque OFF (the user
needs to move the arm / cloth by hand between runs): support the arm when a script ends.
"""
import math
import sys
import time

from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

import os
_ARMS = {"left": ("5B79082903", "so101_follower_1"), "right": ("5AE6058506", "so101_right")}
SERIAL, CALIB_ID = _ARMS[os.environ.get("ARM", "left")]
PORT = f"/dev/serial/by-id/usb-1a86_USB_Single_Serial_{SERIAL}-if00"
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
LIMITS = {"shoulder_pan": (-100, 100), "shoulder_lift": (-100, 100), "elbow_flex": (-100, 100),
          "wrist_flex": (-100, 100), "wrist_roll": (-178, 178), "gripper": (0, 90)}   # user 2026-12-09: grippers click near 100 open, never past 90
HZ = 50
GRIP_MAX_DEG = 90.0       # gripper never opens more than this many degrees from closed


class Arm:
    def __init__(self, torque=True):
        cfg = SO101FollowerConfig(port=PORT, id=CALIB_ID, disable_torque_on_disconnect=False)
        self.robot = SO101Follower(cfg)
        # gripper values are % of the calibrated range, not degrees: cap at GRIP_MAX_DEG of real jaw opening
        # (user 2026-12-09: both grippers clicked at ~100 deg open while the code asked for only 70 %)
        g = self.robot.calibration["gripper"]
        self.lim = dict(LIMITS)
        self.lim["gripper"] = (0, min(LIMITS["gripper"][1], 100 * (GRIP_MAX_DEG / 360 * 4096) / (g.range_max - g.range_min)))
        if torque:
            self.robot.connect(calibrate=False)
        else:                                   # read-only: don't touch torque/config
            self.robot.bus.connect()

    def read(self, tries=5):
        """Present position. Retries: one dropped status packet (e.g. gripper stalling on cloth) must not kill the server."""
        for i in range(tries):
            try:
                return dict(self.robot.bus.sync_read("Present_Position", num_retry=2))
            except ConnectionError:
                if i == tries - 1:
                    raise
                time.sleep(0.2)

    def move_to(self, target, speed=20.0, skip=()):
        return self.path([target], speed, skip=skip)

    def path(self, targets, speed=20.0, duration=None, skip=()):
        """Glide through the joint targets in one smooth motion (eased start/end, no stops in between).
        Joints in skip (e.g. a squeezing gripper) are left alone."""
        start = self.read()
        start["gripper"] = min(start["gripper"], self.lim["gripper"][1])   # already past the cap: first step closes to it
        pts = [start] + [{j: min(max(t.get(j, start[j]), self.lim[j][0]), self.lim[j][1]) for j in JOINTS} for t in targets]
        seg = [max(abs(b[j] - a[j]) for j in JOINTS if j != "gripper") for a, b in zip(pts, pts[1:])]
        seg = [max(x, 1e-6) for x in seg]; cum = [0.0]
        for x in seg:
            cum.append(cum[-1] + x)
        T = duration if duration else max(cum[-1] / speed, 0.5)
        steps = max(int(T * HZ), 1); k = 0
        for i in range(1, steps + 1):
            d = (0.5 - 0.5 * math.cos(math.pi * i / steps)) * cum[-1]
            while k < len(seg) - 1 and d > cum[k + 1]:
                k += 1
            f = min(max((d - cum[k]) / seg[k], 0.0), 1.0); a, b = pts[k], pts[k + 1]
            self.robot.send_action({f"{j}.pos": a[j] + f * (b[j] - a[j]) for j in JOINTS if j not in skip})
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
