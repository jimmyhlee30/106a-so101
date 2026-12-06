"""Hardware-free checks of move.py against a simulated arm (with and without gripper).

  python -m pytest tests/        or        python tests/test_motion.py
"""

import os
import sys
import types

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# Stand-in for arm.py so this runs without LeRobot or an arm attached.
fake_arm = types.ModuleType("arm")
fake_arm.ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
fake_arm.GRIPPER = "gripper"
fake_arm.add_common_args = lambda ap, suppress_defaults=False: None
fake_arm.make_arm = None
sys.modules.setdefault("arm", fake_arm)

import move  # noqa: E402

class _Clock:  # simulated time: sleep() advances the clock instantly
    t = 0.0

    def time(self):
        return self.t

    def sleep(self, s):
        self.t += s


move.time = _Clock()


class SimArm:
    """Follows commands instantly; records every command for checking."""

    def __init__(self, start, gripper):
        self.joints = list(start)
        self.has_gripper = gripper
        self.pos = dict(start)
        self.sent = []

    def get_observation(self):
        return {f"{j}.pos": v for j, v in self.pos.items()}

    def send_action(self, action):
        self.sent.append(dict(action))
        self.pos = {k.removesuffix(".pos"): v for k, v in action.items()}
        return action


START = {"shoulder_pan": 8.6, "shoulder_lift": -63.8, "elbow_flex": 25.0, "wrist_flex": -85.9, "wrist_roll": 0.0}


def check(arm, max_step=5.0):
    prev = None
    for cmd in arm.sent:
        for k, v in cmd.items():
            j = k.removesuffix(".pos")
            lo, hi = move.LIMITS[j]
            assert lo - 1e-6 <= v <= hi + 1e-6, f"{j}={v} outside {lo}..{hi}"
            if prev is not None:
                assert abs(v - prev[k]) <= max_step, f"{j} jumped {abs(v - prev[k]):.2f}"
        prev = cmd


def run_demo(gripper, speed=15, skip_wrist=False):
    start = {joint: START[joint] for joint in fake_arm.ARM_JOINTS[:3]} if skip_wrist else dict(START)
    if gripper:
        start["gripper"] = 40.0
    arm = SimArm(start, gripper)
    move.demo(arm, dict(start), speed)
    check(arm)
    moved = {j for j in arm.joints if max(c[f"{j}.pos"] for c in arm.sent) - min(c[f"{j}.pos"] for c in arm.sent) > 10}
    assert moved == set(arm.joints), f"not every joint moved: {set(arm.joints) - moved}"
    for j in arm.joints:  # ends where it started (wrist_flex started just inside its limit)
        assert abs(arm.pos[j] - move.clamp(j, start[j])) < 1e-6
    assert all(set(cmd) == {f"{joint}.pos" for joint in arm.joints} for cmd in arm.sent)
    return arm


def test_demo_5_joints():
    run_demo(gripper=False)


def test_demo_with_gripper():
    run_demo(gripper=True)


def test_demo_without_wrist():
    run_demo(gripper=False, skip_wrist=True)


def test_fast_speed_still_smooth():
    run_demo(gripper=True, speed=60)


def test_single_moves():
    arm = SimArm(dict(START, gripper=40.0), True)
    move.move_to(arm, {"shoulder_pan": 18.6}, 30)
    move.move_to(arm, {"gripper": 90}, 30)
    move.move_to(arm, {"elbow_flex": 500}, 30)  # clamped to limit
    check(arm)
    assert abs(arm.pos["shoulder_pan"] - 18.6) < 1e-6
    assert abs(arm.pos["gripper"] - 90) < 1e-6
    assert arm.pos["elbow_flex"] == move.LIMITS["elbow_flex"][1]


def test_cli_parsing():
    p = move.build_parser()
    assert p.parse_args(["demo", "--speed", "15"]).speed == 15
    assert p.parse_args(["--speed", "20", "demo"]).speed == 20
    assert p.parse_args(["gripper", "80"]).value == 80
    assert p.parse_args(["pose", "0", "0", "0", "0", "0", "50"]).angles == [0, 0, 0, 0, 0, 50]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
