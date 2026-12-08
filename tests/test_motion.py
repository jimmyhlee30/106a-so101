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


def run_demo(gripper, speed=15):
    start = dict(START, **({"gripper": 40.0} if gripper else {}))
    arm = SimArm(start, gripper)
    move.demo(arm, dict(start), speed)
    check(arm)
    moved = {j for j in arm.joints if max(c[f"{j}.pos"] for c in arm.sent) - min(c[f"{j}.pos"] for c in arm.sent) > 10}
    assert moved == set(arm.joints), f"not every joint moved: {set(arm.joints) - moved}"
    for j in arm.joints:  # ends where it started (wrist_flex started just inside its limit)
        assert abs(arm.pos[j] - move.clamp(j, start[j])) < 1e-6
    return arm


def test_demo_5_joints():
    run_demo(gripper=False)


def test_demo_with_gripper():
    run_demo(gripper=True)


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


def test_uncommanded_joint_outside_limits_stays_put():
    # Rest pose has shoulder_lift (-108.5) below its software limit (-95): a gripper-only move
    # must not drag it to the limit.
    start = dict(START, shoulder_lift=-108.5, gripper=1.8)
    arm = SimArm(start, True)
    move.move_to(arm, {"gripper": 50}, 20)
    assert arm.pos["shoulder_lift"] == -108.5
    assert all(c["shoulder_lift.pos"] == -108.5 for c in arm.sent)
    assert abs(arm.pos["gripper"] - 50) < 1e-6
    assert max(abs(b["gripper.pos"] - a["gripper.pos"]) for a, b in zip(arm.sent, arm.sent[1:])) <= 5.0


def test_grip_sequence():
    import grip

    grip.time = move.time  # simulated clock
    approach = {"shoulder_pan": 10.0, "shoulder_lift": -40.0, "elbow_flex": 30.0, "wrist_flex": -20.0,
                "wrist_roll": 0.0, "gripper": 60.0}
    grasp = dict(approach, shoulder_lift=-20.0, elbow_flex=45.0, wrist_flex=-30.0)
    arm = SimArm(dict(START, gripper=2.0), True)
    grip.run_grip(arm, {"approach": approach, "grasp": grasp}, speed=15)
    check(arm)
    # gripper opened for the approach, closed on the object, stayed closed for the lift
    g = [c["gripper.pos"] for c in arm.sent]
    assert max(g) >= 59.9 and abs(arm.pos["gripper"] - grip.CLOSED) < 1e-6
    i_grasp = next(i for i, c in enumerate(arm.sent) if abs(c["shoulder_lift.pos"] - -20.0) < 1e-6)
    assert all(abs(c["gripper.pos"] - grip.CLOSED) < 1e-6 for c in arm.sent[-20:])
    assert abs(arm.sent[i_grasp]["gripper.pos"] - 60.0) < 1e-6  # still open when it reaches the grasp pose
    # ends back at the approach pose, gripper closed
    for j in arm.joints:
        want = grip.CLOSED if j == "gripper" else approach[j]
        assert abs(arm.pos[j] - want) < 1e-6, j


def test_grip_stays_open_when_grasp_taught_shut():
    # cloth poses for follower2: grasp was recorded with the jaw already closed (1.4%)
    import grip

    grip.time = move.time
    approach = {"shoulder_pan": 3.1, "shoulder_lift": 59.1, "elbow_flex": 20.1, "wrist_flex": -96.7,
                "wrist_roll": 172.3, "gripper": 71.0}
    grasp = dict(approach, shoulder_pan=4.3, shoulder_lift=64.7, elbow_flex=20.7, wrist_flex=-95.8, gripper=1.4)
    assert grip.outside_limits(approach) == [] and grip.outside_limits(grasp) == []
    arm = SimArm(dict(approach, gripper=71.0), True)
    grip.run_grip(arm, {"approach": approach, "grasp": grasp}, speed=15)
    check(arm)
    i_grasp = next(i for i, c in enumerate(arm.sent) if abs(c["shoulder_lift.pos"] - 64.7) < 1e-6)
    assert all(c["gripper.pos"] > 70 for c in arm.sent[: i_grasp + 1])  # open all the way down
    assert abs(arm.pos["gripper"] - grip.CLOSED) < 1e-6 and abs(arm.pos["shoulder_lift"] - 59.1) < 1e-6
    assert abs(arm.pos["wrist_roll"] - 172.3) < 1e-6  # not clamped


def test_grip_lifts_to_taught_lift_pose():
    import grip

    grip.time = move.time
    approach = {"shoulder_pan": 3.4, "shoulder_lift": 47.5, "elbow_flex": 72.9, "wrist_flex": -102.5,
                "wrist_roll": 11.0, "gripper": 75.8}
    grasp = dict(approach, shoulder_lift=44.4, elbow_flex=48.8, wrist_flex=-73.9, gripper=75.6)
    lift = dict(grasp, shoulder_lift=30.0, elbow_flex=40.0, wrist_flex=-60.0, gripper=50.0)
    arm = SimArm(dict(approach), True)
    grip.run_grip(arm, {"approach": approach, "grasp": grasp, "lift": lift}, speed=15)
    check(arm)
    for j in arm.joints:  # ends at the lift pose (not back at approach), gripper still shut
        want = grip.CLOSED if j == "gripper" else lift[j]
        assert abs(arm.pos[j] - want) < 1e-6, j
    i_closed = next(i for i, c in enumerate(arm.sent) if abs(c["gripper.pos"] - grip.CLOSED) < 1e-6)
    assert all(abs(c["gripper.pos"] - grip.CLOSED) < 1e-6 for c in arm.sent[i_closed:])


class BlockableArm:
    """Follows commands instantly unless a joint is blocked at some value; records every command."""

    def __init__(self, start, blocked=None):
        self.pos, self.blocked, self.sent = dict(start), dict(blocked or {}), []

    def read(self):
        return dict(self.pos)

    def send(self, cmd):
        self.sent.append(dict(cmd))
        for j, v in cmd.items():
            wall = self.blocked.get(j)
            self.pos[j] = min(v, wall) if wall is not None else v


def _guarded(start, blocked=None, **kw):
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "camera"))
    import guarded_server as g

    arm = BlockableArm(start, blocked)
    return g, arm, g.Guarded(arm.read, arm.send, sleep=lambda s: None, **kw)


REST = dict(START, gripper=49.0)


def _max_step(sent):
    return max(abs(b[j] - a[j]) for a, b in zip(sent, sent[1:]) for j in a if j != "gripper")


def test_guarded_speed_is_capped():
    g, arm, ga = _guarded(REST, max_speed=10.0)
    ga.move({"shoulder_pan": 48.6}, speed=60)          # asks for 60 deg/s over 40 deg
    assert abs(arm.pos["shoulder_pan"] - 48.6) < 1e-6
    assert _max_step(arm.sent) <= 10.0 * 1.6 / g.HZ + 1e-6      # eased profile peaks at pi/2 * average


def test_guarded_refuses_out_of_limit_target_before_moving():
    g, arm, ga = _guarded(REST)
    try:
        ga.move({"elbow_flex": 130.0})
    except g.Abort:
        pass
    else:
        raise AssertionError("limit not enforced")
    assert arm.sent == []


def test_guarded_stall_stops_pushing_then_retraces():
    g, arm, ga = _guarded(REST, blocked={"elbow_flex": 40.0})
    ga.move({"shoulder_pan": 20.0})
    try:
        ga.move({"elbow_flex": 80.0})
    except g.Abort:
        pass
    else:
        raise AssertionError("stall not detected")
    assert arm.sent[-1]["elbow_flex"] == arm.pos["elbow_flex"] == 40.0      # goal = where it is
    assert max(c["elbow_flex"] for c in arm.sent) <= 40.0 + g.STALL_DEG + 2
    assert ga.go_home()
    assert all(abs(arm.pos[j] - REST[j]) < 1e-6 for j in g.J5)


def test_guarded_stop_request_halts_mid_move():
    ticks = iter(range(10_000))
    g, arm, ga = _guarded(REST, should_stop=lambda: next(ticks) == 40)
    try:
        ga.move({"shoulder_pan": 68.6})
    except g.Abort:
        pass
    else:
        raise AssertionError("stop ignored")
    assert arm.pos["shoulder_pan"] < 30.0
    assert ga.go_home() and abs(arm.pos["shoulder_pan"] - REST["shoulder_pan"]) < 1e-6    # stop does not block the way back


def test_guarded_gripper_closing_on_something_is_not_a_stall():
    g, arm, ga = _guarded(dict(REST, gripper=70.0))
    arm.send = lambda cmd: (arm.sent.append(dict(cmd)), arm.pos.update({j: v for j, v in cmd.items() if j != "gripper"}))
    ga.send = arm.send
    ga.move({"gripper": 2.0})
    assert arm.sent[-1]["gripper"] == 2.0


def test_guarded_way_home_skips_points_already_backed_out_of():
    g, arm, ga = _guarded(REST)
    start, low, lift = {"shoulder_pan": 20.0}, {"shoulder_pan": 20.0, "elbow_flex": 50.0}, {"elbow_flex": 30.0}
    ga.move(dict(REST, **start))
    ga.move(low)
    ga.move(lift)
    ga.move(dict(REST, **start))                       # back at the first waypoint
    n = len(arm.sent)
    assert ga.go_home()
    assert max(c["elbow_flex"] for c in arm.sent[n:]) <= REST["elbow_flex"] + 1e-6      # never revisits "low"


def test_guarded_limits_follow_the_range_stored_in_the_motors():
    g, arm, ga = _guarded(REST)
    cal = lambda lo, hi: types.SimpleNamespace(range_min=lo, range_max=hi)
    file_cal = {j: cal(1043, 3371) for j in g.J5}
    motor_cal = {j: cal(795, 3127) for j in g.J5}      # motors stop about 21 deg short of the file's top
    ga.limits = g.reachable_limits(file_cal, motor_cal)
    assert 80.0 < ga.limits["elbow_flex"][1] < 82.0 and ga.limits["elbow_flex"][0] == -100
    try:
        ga.move({"elbow_flex": 90.0})
    except g.Abort:
        pass
    else:
        raise AssertionError("motor range not enforced")
    assert arm.sent == []


def test_claw_closes_only_after_the_operator_confirms():
    g, _, _ = _guarded(REST)
    answers, heights = iter(["d", "d", "x", "u", "c"]), []
    dz = g.wait_for_contact(lambda prompt: next(answers), heights.append, log=lambda *_: None)
    assert [round(1000 * h) for h in heights] == [-2, -4, -2] and round(1000 * dz) == -2


def test_claw_nudges_are_bounded_and_quit_never_closes():
    g, _, _ = _guarded(REST)
    answers, heights = iter(["d"] * 20 + ["q"]), []
    dz = g.wait_for_contact(lambda prompt: next(answers), heights.append, log=lambda *_: None)
    assert dz is None and min(heights) >= -g.NUDGE_LIMIT - 1e-9


def test_outside_limits_detected():
    import grip

    assert grip.outside_limits({"shoulder_lift": -108.5, "gripper": 50}) == ["shoulder_lift"]
    assert grip.outside_limits({"shoulder_lift": -50.0, "gripper": 50}) == []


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
