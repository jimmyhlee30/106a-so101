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


def test_approach_lifts_first_then_travels_high_then_comes_down():
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "camera"))
    from guarded_server import approach_points

    now, start = (0.10, -0.10, 0.03), (0.27, 0.05, 0.15)
    pts = approach_points(now, start, 0.22)
    rise = [p for n, p in pts if n.startswith("rise")]
    over = [p for n, p in pts if n.startswith("over")]
    assert all(p[:2] == now[:2] for p in rise) and abs(rise[-1][2] - 0.22) < 1e-9     # straight up first
    assert all(abs(p[2] - 0.22) < 1e-9 for p in over)                                  # across, staying high
    assert all(abs(over[-1][i] - start[i]) < 1e-9 for i in (0, 1))                     # ends above the start
    assert pts[-1][0] == "above" and start[2] < pts[-1][1][2] < 0.22
    high = approach_points((0.2, 0.0, 0.30), start, 0.22)                              # already high: no rise
    assert not any(n.startswith("rise") for n, _ in high) and all(p[2] == 0.30 for n, p in high if n[0] == "o")


def test_level_slide_comes_down_off_the_cloth_then_slides_in_flat():
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "camera"))
    from guarded_server import level_slide_points

    edge, rad = (0.30, 0.0, 0.10), (1.0, 0.0, 0.0)
    pts = level_slide_points(edge, rad, 0.10, under=0.02, back=0.03)
    down = [p for n, p in pts if n == "start" or n.startswith("down")]
    slide = [p for n, p in pts if n.startswith("slide")]
    assert all(abs(p[0] - 0.27) < 1e-9 for p in down)                       # beside the cloth while descending
    assert down[0][2] > down[1][2] > down[2][2] > down[3][2] == 0.10
    assert all(p[2] == 0.10 for p in slide)                                 # flat all the way in
    assert all(b[0] > a[0] for a, b in zip(slide, slide[1:]))
    assert abs(slide[-1][0] - 0.32) < 1e-9                                  # ends at the pinch point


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


class FakeRemote:
    """What place.py talks to: a guarded arm, with the move log and a stop flag."""

    def __init__(self, ga):
        self.ga, self.q, self.ops, self.stopped = ga, dict(ga.cmd), [], False

    def __call__(self, op, q=None, speed=10, seconds=0.0):
        if op == "stay":
            self.stayed_after = len(self.ops)
            return self.ga.stay()
        self.ops.append((q, seconds))
        self.ga.move(q, speed, seconds)

    def stop(self):
        self.stopped = True


def _two_arms(blocked=None):
    base = dict(REST, gripper=40.0)
    _, left_arm, left = _guarded(base)
    _, right_arm, right = _guarded(base, blocked)
    import place

    return place, {"left": FakeRemote(left), "right": FakeRemote(right)}, (left_arm, right_arm), base


def test_two_arms_start_and_finish_each_move_together():
    place, arms, (a, b), base = _two_arms()
    now = {n: dict(base) for n in arms}
    place.move_together(arms, {"left": {"shoulder_pan": 20.0}, "right": {"shoulder_pan": 35.0}}, 10, now)
    assert arms["left"].ops[0][1] == arms["right"].ops[0][1] and len(a.sent) == len(b.sent)
    assert now["right"]["shoulder_pan"] == 35.0


def test_two_arms_a_stall_stops_only_the_moving_arms():
    place, arms, _, base = _two_arms(blocked={"elbow_flex": 33.0})
    now = {n: dict(base) for n in arms}
    for targets, stopped in (({"right": {"elbow_flex": 60.0}}, False),
                             ({"left": {"elbow_flex": 60.0}, "right": {"elbow_flex": 60.0}}, True)):
        try:
            place.move_together(arms, targets, 10, now)
        except RuntimeError as e:
            assert "right" in str(e)
        else:
            raise AssertionError("stall not reported")
        assert arms["left"].stopped is stopped


def test_camera_carry_puts_the_cloth_square_under_the_needle():
    _guarded(REST)
    import numpy as np
    import place_cam

    up, away = np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.0, 1.0])
    M = place_cam.machine_frame(np.array([0.0, -0.1, 0.5]), np.array([1.0, 0.02, 0.0]), up)
    x, f, z = M.T
    assert f @ away > 0.99 and z @ up > 0.99 and abs(x @ f) < 1e-9
    turn = np.radians(20)                                    # the cloth lies turned on the table
    across = x * np.cos(turn) + f * np.sin(turn)
    lead_dir = -x * np.sin(turn) + f * np.cos(turn)
    mid = np.array([0.02, 0.05, 0.35])
    pinch = {"left": mid - 0.065 * across, "right": mid + 0.065 * across}
    needle = np.array([0.0, 0.0, 0.52])
    paths = place_cam.carry_targets(pinch, needle, M, lead_dir, lead=0.04, inset=0.015)
    down = {s: dict(p)["down"] for s, p in paths.items()}
    assert abs(np.linalg.norm(down["right"] - down["left"]) - 0.13) < 1e-9          # stays stretched
    assert abs((down["right"] - down["left"]) @ f) < 1e-9                           # square to the machine
    spot = (down["left"] + down["right"]) / 2 + f * 0.025                           # 25 mm ahead of the claws
    assert np.linalg.norm(spot - (needle + z * place_cam.SET_DOWN)) < 1e-9
    for side, sign in (("left", -1), ("right", 1)):
        pts = dict(paths[side])
        assert (pts["lift"] - pinch[side]) @ z > 0.04                              # up before travelling
        assert (pts["in"] - pts["travel4"]) @ f > 0.04                             # slides in towards the back
        assert (pts["out"] - pts["down"]) @ x * sign > 0.03                        # pulls out sideways ...
        assert abs((pts["out"] - pts["down"]) @ z) < 1e-9                          # ... without lifting
        assert (pts["away"] - pts["out"]) @ z > 0.05
    names = {tuple(n for n, _ in p) for p in paths.values()}
    assert len(names) == 1                                                          # arms stay in step


def _auto():
    _guarded(REST)                                       # puts camera/ on the path
    import calib_auto

    return calib_auto


def test_auto_calibration_poses_stay_near_the_seed_and_inside_limits():
    c = _auto()
    seed = {"shoulder_pan": 20.0, "shoulder_lift": -30.0, "elbow_flex": 20.0, "wrist_flex": -20.0, "wrist_roll": 0.0}
    limits = dict(c.LIMITS, elbow_flex=(-100, 30.0))
    poses = c.make_poses(seed, limits, 24)
    assert len(poses) == 24 and poses[0] == seed
    for q in poses:
        for j in c.J5:
            assert limits[j][0] + c.MARGIN <= q[j] <= limits[j][1] - c.MARGIN or q == seed
            assert abs(q[j] - seed[j]) <= c.SPREAD[j] + 1e-9
    pans = [q["shoulder_pan"] for q in poses]
    assert max(pans) - min(pans) > 30                    # a narrow pan range gave a bad fit before


def test_auto_calibration_open_poses_are_far_from_the_folded_rest_and_inside_limits():
    c = _auto()
    for side, pose in c.OPEN.items():
        assert set(pose) == set(c.J5) and pose["shoulder_lift"] > -70 and pose["elbow_flex"] < 70
        poses = c.make_poses(pose, c.LIMITS, 24)
        assert poses[0] == pose and all(c.LIMITS[j][0] <= q[j] <= c.LIMITS[j][1] for q in poses for j in c.J5)


def test_guarded_parks_at_the_given_rest_instead_of_where_it_started():
    held_open = dict(REST, shoulder_lift=-30.0, elbow_flex=40.0)
    rest = {j: REST[j] for j in ("shoulder_pan", "wrist_flex", "wrist_roll")}
    rest.update(shoulder_lift=-101.5, elbow_flex=98.5)          # folded: past the normal limits
    for blocked in (None, {"shoulder_pan": 30.0}):               # normal end, and after a stall
        g, arm, ga = _guarded(held_open, blocked, park=rest)
        try:
            ga.move({"shoulder_pan": 50.0})
            assert blocked is None
        except g.Abort:
            assert blocked
        assert ga.go_home()
        assert all(abs(arm.pos[j] - rest[j]) < 1e-6 for j in g.J5)
        assert arm.pos["gripper"] == held_open["gripper"]


def test_guarded_refuses_a_park_pose_that_is_not_plausible():
    g, _, _ = _guarded(REST)
    good = {j: 0.0 for j in g.J5}
    assert g.parse_park("0,-101.5,98.5,-87,-28")["shoulder_lift"] == -101.5
    for bad in ("0,0,0,0", "0,-130,0,0,0", "0,nan,0,0,0"):
        try:
            g.parse_park(bad)
        except g.Abort:
            continue
        raise AssertionError(f"accepted {bad}")


def test_auto_calibration_never_goes_much_lower_than_the_chosen_pose():
    c = _auto()
    chosen = {"shoulder_pan": 0.0, "shoulder_lift": -30.0, "elbow_flex": 30.0, "wrist_flex": 0.0, "wrist_roll": 0.0}
    # stand-in model: leaning the shoulder or wrist forward (positive) lowers the claw
    height = lambda q: (0.25 - 0.004 * (q["shoulder_lift"] + 30), 0.20 - 0.003 * q["wrist_flex"])
    poses = c.make_poses(chosen, c.LIMITS, 24, height=height)
    assert len(poses) == 24
    for q in poses:
        assert all(h >= h0 - c.MAX_DROP_M - 1e-9 for h, h0 in zip(height(q), height(chosen)))
    pans = [q["shoulder_pan"] for q in poses]
    assert max(pans) - min(pans) > 30
    try:
        c.make_poses(chosen, c.LIMITS, 24, height=lambda q: (0.10, 0.02))
    except ValueError:
        pass
    else:
        raise AssertionError("accepted a pose with the claw near the table")


def test_auto_calibration_keeps_good_views_and_returns_to_the_seed():
    c = _auto()
    start = dict(REST, gripper=40.0)
    _, arm, ga = _guarded(start)
    remote = FakeRemote(ga)
    seed = {"shoulder_pan": 20.0, "shoulder_lift": -50.0, "elbow_flex": 30.0, "wrist_flex": -60.0, "wrist_roll": 0.0}
    poses = c.make_poses(seed, c.LIMITS, 6)
    views = iter([True, False, True, True, False, True])
    saved = []
    c.collect(remote, poses, lambda i: {"i": i} if next(views) else None, saved, speed=10,
              sleep=lambda s: None, log=lambda *_: None)
    assert [r["i"] for r in saved] == [0, 1, 2, 3]       # numbered over the saved views only
    assert all(abs(arm.pos[j] - seed[j]) < 1e-6 for j in c.J5)
    assert ga.go_home() and all(abs(arm.pos[j] - start[j]) < 1e-6 for j in c.J5)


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


def test_a_garbled_reply_is_retried_and_a_failed_start_leaves_torque_off():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "camera"))
    import guarded_server as g

    calls = []

    class Bus:
        def __init__(self, fail_on_enable):
            self.fail = fail_on_enable

        def disable_torque(self, num_retry=0):
            calls.append("off")

        def enable_torque(self, num_retry=0):
            calls.append("on")
            if self.fail:
                raise ConnectionError("Incorrect status packet!")

    g.energise(Bus(False), lambda: calls.append("configure"))
    assert calls == ["off", "configure", "on"]
    calls.clear()
    try:
        g.energise(Bus(True), lambda: calls.append("configure"))
    except ConnectionError:
        pass
    else:
        raise AssertionError("error swallowed")
    assert calls == ["off", "configure", "on", "off"]

    left = [2]

    def flaky(x):
        if left[0]:
            left[0] -= 1
            raise ConnectionError("garbled")
        return x

    assert g.retried(flaky, 7) == 7
    left[0] = 99
    try:
        g.retried(flaky, 7)
    except ConnectionError:
        return
    raise AssertionError("never gave up")


def test_both_grippers_get_the_same_shut_and_open_positions_unless_recalibrated():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "camera"))
    import guarded_server as g

    cal = lambda homing: types.SimpleNamespace(homing_offset=homing, range_min=1332, range_max=3496)
    for side, (homing, shut) in g.GRIP_SHUT.items():
        lo, hi = g.gripper_range(side, cal(homing))
        assert lo == shut - g.GRIP_SQUEEZE and hi == shut + g.GRIP_SPAN_OPEN
        assert lo + 0.02 * (hi - lo) < shut - 300                # "closed" (2) squeezes well past shut
        assert 1332 <= lo < hi <= 3496
    assert g.gripper_range("left", cal(1459)) is None


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
