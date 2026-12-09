"""Our two-arm pickup with pretend arms and planners: nothing connects, nothing moves. Needs numpy.

    python tests/test_pick_two.py
"""
import os
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "camera"))
import pick_two as P  # noqa: E402


class Arm:
    def __init__(self, log, name, fail_at=None):
        self.log, self.name, self.fail_at, self.stopped, self.n = log, name, fail_at, False, 0
        self.q = {**{j: 0.0 for j in P.place.J5}, "gripper": 50.0, "height": 0.0}

    def __call__(self, op, q=None, speed=None, seconds=None):
        if op == "read":
            return {"q": dict(self.q)}
        self.n += 1
        if self.n == self.fail_at:
            raise RuntimeError("blocked")
        self.log.append((self.name, q["height"], q["shoulder_pan"], q["gripper"], seconds))

    def stop(self):
        self.stopped = True


def side(name, apart=0.15):
    """q is [along (mm), height (m), 0, 0, 0]; the claw sits at x = -/+ apart/2, moved by along."""
    x = -apart / 2 if name == "left" else apart / 2

    def fk(q):
        T = np.eye(4)
        T[:3, 3] = [x + q[0] / 1000 * (1 if name == "left" else -1), 0.0, q[1]]
        return T

    def to_cmd(q, grip):
        return {**{j: 0.0 for j in P.place.J5}, "shoulder_pan": float(q[0]), "height": round(float(q[1]), 3),
                "gripper": grip}

    def q(along, h):
        return np.array([along, h, 0.0, 0.0, 0.0])

    m = SimpleNamespace(
        to_cmd=to_cmd, GRIP_OPEN=100.0, GRIP_CLOSED=2.0, Rc=np.eye(3), tc=np.zeros(3), ik=SimpleNamespace(fk=fk),
        to_urdf=lambda j: np.zeros(5),   # joints read back: the pretend arm reports all zero
        solve_axes=lambda t, q_from, finger: np.array([(t[0] - x) * 1000 * (1 if name == "left" else -1),
                                                       t[2], 0.0, 0.0, 0.0]),
        plan_side=lambda det, dep, q0, a: [("start", q(0, .1)), ("down", q(0, 0)), ("slide", q(10, 0)),
                                           ("lift", q(10, .05))],
        plan_approach=lambda q0, start: [("rise", q(0, .2)), ("over", q(0, .15))])
    m.plan_swing = lambda det, dep, q0, a, tilt, above: m.plan_side(det, dep, q0, a)
    return SimpleNamespace(name=name, m=m)


OPTS = SimpleNamespace(slide=False, tilt=None)


def planned(**kw):
    sides = [side("left", **kw), side("right", **kw)]
    P.plan(sides, None, None, {"left": {}, "right": {}}, OPTS)
    return sides


def run(answers, fail_at=None, **kw):
    log = []
    arms = {"left": Arm(log, "left"), "right": Arm(log, "right", fail_at)}
    it = iter(answers)
    return log, arms, (lambda: P.pick(planned(), arms, lambda prompt: next(it), log=lambda *_: None, **kw))


def of(log, name):
    return [e for e in log if e[0] == name]


def refused(fn, words):
    try:
        fn()
    except RuntimeError as e:
        assert words in str(e), e
    else:
        raise AssertionError("accepted")


def test_both_arms_move_in_step_close_when_told_and_set_down_before_opening():
    log, _, go = run(["c", ""])
    assert go()
    left, right = of(log, "left"), of(log, "right")
    assert len(left) == len(right) and [e[4] for e in left] == [e[4] for e in right]    # same duration each move
    grips = [e[3] for e in left]
    first = grips.index(2.0)
    assert all(g == 100.0 for g in grips[:first]) and left[first][1:3] == (0.0, 10.0)   # closes where it slid to
    opened = first + grips[first:].index(100.0)
    assert left[opened][1] == 0.0                                                       # set down before opening
    assert max(e[1] for e in left[first:opened]) == 0.04                                # it was lifted in between


def test_backing_out_never_closes():
    log, _, go = run(["q"])
    assert not go()
    assert all(e[3] == 100.0 for e in log)


def test_each_claw_is_raised_on_its_own():
    log, _, go = run(["lu", "lu", "rd", "c", ""])
    assert go()
    closed = {n: next(e for e in of(log, n) if e[3] == 2.0) for n in ("left", "right")}
    assert closed["left"][1] == 0.004 and closed["right"][1] == -0.002


def test_a_blocked_arm_stops_the_other():
    log, arms, go = run([], fail_at=3)
    refused(go, "right")
    assert arms["left"].stopped and not any(e[3] == 2.0 for e in log)


def test_claws_planned_too_close_together_are_refused():
    refused(lambda: planned(apart=0.05), "from each other")


def test_one_arm_without_a_plan_stops_everything():
    sides = [side("left"), side("right")]

    def no(*a):
        raise RuntimeError("out of reach")

    sides[1].m.plan_side = no
    refused(lambda: P.plan(sides, None, None, {"left": {}, "right": {}}, OPTS), "right arm")


def test_a_pose_past_a_motor_limit_is_refused():
    wide = {j: (-100, 100) for j in P.place.J5 + ["gripper", "height"]}
    sides = planned()
    P.check_limits(sides, {"left": wide, "right": wide})
    refused(lambda: P.check_limits(sides, {"left": wide, "right": {**wide, "shoulder_pan": (-5, 5)}}), "right arm")


def test_a_folded_arm_goes_by_way_of_the_open_pose_only_if_the_move_stays_high():
    def model(side_name, dips):
        s = side(side_name)
        pose = {}

        def set_q(q):
            pose["q"] = np.asarray(q, float)

        def frame(name):
            T = np.eye(4)
            q = pose["q"]
            low = dips and 0.02 < q[0] < 0.08                  # sags in the middle of the move
            T[:3, 3] = [0.2, 0.0, 0.0 if low else q[1]]
            return T

        s.m.ik.set_q, s.m.ik.robot = set_q, SimpleNamespace(get_T_world_frame=frame)
        s.m.to_urdf = lambda j: np.array([0.0, 0.25, 0.0, 0.0, 0.0])
        return s.m

    target = np.array([0.1, 0.15, 0.0, 0.0, 0.0])
    way = P.via_open(model("left", False), "left", target, floor=0.14)
    assert len(way) == 2 and np.allclose(way[1], target)
    refused(lambda: P.via_open(model("left", True), "left", target, floor=0.14), "dip")


def test_the_most_level_claw_that_works_is_used():
    s = side("left")
    tried = []

    def only_ten_deg_from_8_cm(det, dep, q0, a, tilt, above):
        tried.append((tilt, above))
        if tilt < 10 or above < 0.08:
            raise RuntimeError("no IK")
        return s.m.plan_side(det, dep, q0, a)

    s.m.plan_swing = only_ten_deg_from_8_cm
    P.plan_arm(s, None, None, np.zeros(5), OPTS)
    assert tried[-1] == (10, 0.08) and tried[0] == (0, 0.05)


def test_a_choice_past_a_motor_limit_is_skipped_for_the_next():
    s = side("left")

    def tilt_sets_the_pan(det, dep, q0, a, tilt, above):
        return [("start", np.array([20.0 - tilt, 0.1, 0, 0, 0])), ("in", np.array([20.0 - tilt, 0.0, 0, 0, 0]))]

    s.m.plan_swing = tilt_sets_the_pan
    wide = {j: (-100, 100) for j in P.place.J5 + ["gripper", "height"]}
    opts = SimpleNamespace(slide=False, tilt=None, limits={"left": {**wide, "shoulder_pan": (-100, 12)}})
    full, _ = P.plan_arm(s, None, None, np.zeros(5), opts)
    assert full[0][1][0] == 10.0                                # 0 and 5 deg needed 20 and 15


def test_base_turn_goes_sideways_under_the_edge_to_the_pinch_point():
    import pinch_left as L

    pinch = np.array([0.26, 0.0, 0.07])
    outward = np.array([-0.3, 0.954, 0.0])                      # off the cloth: mostly counter-clockwise
    pts = L.swing_points(pinch, outward, inset=0.015, z_grasp=0.07, back=0.03, above=0.05)
    names, xyz = [p[0] for p in pts], np.array([p[1] for p in pts])
    assert names[0] == "start" and names[-1] == "swing5" and np.allclose(xyz[-1], pinch)
    assert np.allclose(np.hypot(xyz[:, 0], xyz[:, 1]), 0.26)    # an arc about the base
    assert (xyz[0] - pinch)[:3] @ outward > 0.03                # starts well off the cloth
    n = len(xyz) - 5                                            # the last five are the sweep in
    assert xyz[0, 2] > xyz[n - 1, 2] == 0.07 and np.allclose(xyz[:n, :2], xyz[0, :2])   # straight down first
    assert np.all(np.diff(xyz[:n, 2]) >= -0.0251) and np.allclose(xyz[n:, 2], 0.07)     # small steps, then level
    for bad in (np.array([-1.0, 0.0, 0.0]), np.array([0.5, 0.866, 0.0])):
        try:
            L.swing_points(pinch, bad, 0.015, 0.07, 0.03, 0.05)
        except RuntimeError:
            continue
        raise AssertionError("accepted")


def test_going_deeper_turns_further_in_without_reaching_further():
    import pinch_left as L

    pinch = np.array([0.26, 0.0, 0.07])
    for outward in (np.array([-0.3, 0.954, 0.0]), np.array([-0.3, -0.954, 0.0])):
        deep, inset = L.turn_further(pinch, outward, 0.015, 0.015)
        assert abs(inset - 0.030) < 1e-9 and abs(np.hypot(*deep[:2]) - 0.26) < 1e-9 and deep[2] == 0.07
        assert abs((deep - pinch)[:2] @ outward[:2] + 0.015) < 0.001      # 1.5 cm further into the cloth
        old = L.swing_points(pinch, outward, 0.015, 0.07, 0.03, 0.05)
        new = L.swing_points(deep, outward, inset, 0.07, 0.03, 0.05)
        assert np.linalg.norm(old[0][1] - new[0][1]) < 0.002              # starts down in the same place


def pulls(log, name):
    """How far each claw is moved out while closed, in mm beyond where it closed."""
    closed = [e for e in of(log, name) if e[3] == 2.0]
    return [round(abs(e[2] - closed[0][2])) for e in closed]


def test_it_tugs_until_flat_then_relaxes_before_setting_down():
    seen = iter([0.012, 0.008, 0.003])
    log, _, go = run(["c", ""], bow=lambda at: next(seen))
    assert go()
    for name in ("left", "right"):
        mm = pulls(log, name)
        assert max(mm) == 6 and mm[-1] == 0                     # two tugs, then back before lowering
    out = [e for e in of(log, "left") if e[3] == 2.0]
    assert all(e[1] == 0.04 for e, mm in zip(out, pulls(log, "left")) if mm)     # only pulls while lifted


def test_tugging_never_passes_its_limit_and_can_be_done_by_hand():
    log, _, go = run(["c", ""], bow=lambda at: 0.05)
    assert go() and max(pulls(log, "left")) == 12
    log, _, go = run(["c", "t", "t", "r", ""])                  # no camera: by hand
    assert go() and max(pulls(log, "left")) == 6 and pulls(log, "left")[-1] == 0
    log, _, go = run(["c", "t", ""], tug=0.0)
    refused_nothing = go()
    assert refused_nothing and max(pulls(log, "left")) == 0


def test_the_curve_is_the_middle_below_the_ends():
    m = SimpleNamespace(CX=50.0, CY=50.0, FX=100.0, FY=100.0, Rc=np.diag([1.0, -1.0, -1.0]), tc=np.array([0.0, 0.0, 0.5]))
    flat = np.full((100, 100), 0.45, np.float32)
    a, b = np.array([10.0, 50.0]), np.array([90.0, 50.0])
    assert abs(P.cloth_bow(m, flat, a, b)) < 1e-6
    sag = flat.copy()
    sag[:, 30:70] = 0.465                                       # middle 15 mm farther from a camera looking down
    assert abs(P.cloth_bow(m, sag, a, b) - 0.015) < 1e-6
    assert P.cloth_bow(m, np.zeros((100, 100), np.float32), a, b) is None


def test_each_arm_can_be_levelled_while_holding_and_returns_before_setting_down():
    log, _, go = run(["c", "ru", "ru", "ld", "t", ""])
    assert go()
    closed = {n: [e[1] for e in of(log, n) if e[3] == 2.0] for n in ("left", "right")}
    assert max(closed["right"]) == 0.048 and 0.036 in closed["left"]
    assert closed["right"][-1] == 0.0 and closed["left"][-1] == 0.0           # set down level
    log, _, go = run(["c"] + ["lu"] * 9 + [""])
    assert go() and max(e[1] for e in of(log, "left") if e[3] == 2.0) == 0.06      # 4 cm lift + 2 cm at most


def test_the_grip_moves_a_little_when_the_pinch_point_cannot_be_reached():
    s = side("left")
    plain = s.m.plan_side
    tried = []

    def needs_farther(det, dep, q0, a, tilt, above):
        tried.append((tilt, a.pull))
        if a.pull > -0.01:
            raise RuntimeError("elbow at its limit")
        return plain(det, dep, q0, a)

    s.m.plan_swing = needs_farther
    P.plan_arm(s, None, None, np.zeros(5), SimpleNamespace(slide=False, tilt=None))
    assert tried[-1] == (0, -0.01)                              # stays level; moves only as far as needed
    assert max(abs(p) for p in P.SHIFTS) <= 0.015


def fake_carry(at):
    """over: forward to 'before'; in: set down at height .15; leave and home: open, up, away."""
    q = lambda along, h: np.array([along, h, 0.0, 0.0, 0.0])
    both = lambda along, h: {"left": q(along, h), "right": q(along, h)}
    return {"over": [both(100, .16), both(200, .16)], "in": [both(250, .15)], "leave": [both(300, .15)],
            "home": [both(300, .2), both(0, .2)]}


def left_moves(answers, **kw):
    log, _, go = run(answers, place_it=fake_carry, **kw)
    assert go()
    return [(e[2], e[1], e[3]) for e in of(log, "left")]           # along, height, gripper


def test_placing_carries_closed_opens_only_at_the_needle_and_goes_home():
    moves = left_moves(["c", "g", "", ""])
    opened = next(i for i, m in enumerate(moves) if m[2] == 100.0 and i > 6)
    assert moves[opened][:2] == (250.0, 0.15)                       # lets go at the needle, not before
    assert [m[0] for m in moves[opened:]] == [250.0, 300.0, 300.0, 0.0]
    assert all(m[2] == 100.0 for m in moves[opened:])               # and never closes or returns to the pickup spot
    closed = [m for m in moves if m[2] == 2.0]
    assert [m[0] for m in closed][-3:] == [100.0, 200.0, 250.0]


def test_bringing_it_back_stays_closed_and_ends_with_a_normal_set_down():
    for answers, farthest in ((["c", "g", "b", ""], 200.0), (["c", "g", "", "b", ""], 250.0)):
        moves = left_moves(answers)
        along = [m[0] for m in moves if m[2] == 2.0]
        assert max(along) == farthest
        first_open = next(i for i, m in enumerate(moves) if m[2] == 100.0 and i > 6)
        assert moves[first_open][1] == 0.0 and moves[first_open][0] < 100      # set down where it was picked up


def test_a_carry_that_cannot_be_planned_keeps_holding():
    def no(at):
        raise RuntimeError("out of reach")

    log, _, go = run(["c", "g", ""], place_it=no)
    assert go()
    assert max(e[2] for e in of(log, "left")) < 100


def test_each_arm_can_rise_its_own_amount_to_one_level():
    log, _, go = run(["lu", "c", ""], lift={"left": 0.09, "right": 0.06})
    assert go()
    top = {n: max(e[1] for e in of(log, n) if e[3] == 2.0) for n in ("left", "right")}
    assert top == {"left": 0.09, "right": 0.06}                      # the contact nudge does not add to it


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
