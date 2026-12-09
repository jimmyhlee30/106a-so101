"""The close calibration pass: planned poses with a pretend arm, and fitting two folders together.

    sim/.venv/bin/python tests/test_calib_near.py
"""
import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "camera"))
import calib_near as N  # noqa: E402
import handeye_fit  # noqa: E402
import pick_two  # noqa: E402

PINCH, Z = np.array([0.33, 0.0, 0.0]), 0.0


def solve(target, tilt, seed):
    """Pretend arm whose joint angles are just the claw position."""
    return np.array([target[0], target[1], target[2], 0.0, 0.0])


def ok(q):
    return bool(q[2] >= Z + N.CLEAR and np.hypot(q[0], q[1]) <= np.hypot(*PINCH[:2]) + N.BEYOND)


def test_poses_surround_the_pickup_stay_high_and_never_reach_past_it():
    poses = N.near_poses(solve, ok, PINCH, Z)
    P = np.array(poses)
    assert len(poses) >= N.MIN_POSES and all(ok(q) for q in poses)
    assert P[:, 2].min() < 0.11 and P[:, 2].max() > 0.17          # down to the pickup height and above it
    assert P[:, 0].max() <= PINCH[0] + N.BEYOND and np.abs(P[:, 1]).max() <= N.ACROSS + 1e-9
    assert all(N.path_clear(a, b, ok) for a, b in zip(poses, poses[1:] + poses[:1]))


def test_a_move_that_would_dip_on_the_way_is_not_taken():
    def has_post(q):                                              # something in the middle of the space
        return ok(q) and not (abs(q[1]) < 0.01 and q[2] < 0.12)

    try:
        poses = N.near_poses(solve, has_post, PINCH, Z)
    except RuntimeError:
        return
    assert all(N.path_clear(a, b, has_post) for a, b in zip(poses, poses[1:] + poses[:1]))


def test_the_claw_keeps_its_distance_from_what_the_camera_sees():
    class Model:
        class ik:
            @staticmethod
            def set_q(q):
                Model.q = q

            class robot:
                @staticmethod
                def get_T_world_frame(name):
                    T = np.eye(4)
                    T[:3, 3] = Model.q[:3] - ([0.08, 0, 0] if name == "wrist_link" else 0)
                    return T

    thing = np.array([[0.30, 0.0, 0.15]])
    ok_gap = N.gap_check(Model, thing, 0.04)
    assert not ok_gap(np.array([0.31, 0.0, 0.15, 0, 0]))          # claw beside it
    assert not ok_gap(np.array([0.36, 0.01, 0.15, 0, 0]))         # the wrist-to-claw line passes it
    assert ok_gap(np.array([0.30, 0.0, 0.25, 0, 0]))
    assert N.gap_check(Model, np.empty((0, 3)), 0.04)(np.zeros(5))


def test_stray_depth_specks_are_not_obstacles_but_surfaces_are():
    surface = np.array([[x, y, 0.1] for x in np.arange(0, 0.05, 0.004) for y in np.arange(0, 0.05, 0.004)])
    speck = np.array([[0.2, 0.2, 0.2], [0.201, 0.2, 0.2]])
    kept = pick_two.solid(np.vstack([surface, speck]))
    assert len(kept) > 0.9 * len(surface) and kept[:, 0].max() < 0.06
    assert len(pick_two.solid(np.empty((0, 3)))) == 0


def test_a_depth_speck_in_one_picture_is_averaged_away():
    frames = np.full((5, 2, 2), 0.5, np.float32)
    frames[2, 0, 0] = 0.2                                        # a speck, once
    frames[:3, 1, 1] = 0.0                                       # mostly no reading
    out = pick_two.steady_depth(frames)
    assert out[0, 0] == 0.5 and out[1, 1] == 0.0 and out[0, 1] == 0.5


def test_an_unreachable_pinch_point_is_refused():
    for bad_solve in (lambda *a: None, lambda t, tilt, s: None if s is not None else solve(t, tilt, s)):
        try:
            N.near_poses(bad_solve, ok, PINCH, Z)
        except RuntimeError:
            continue
        raise AssertionError("accepted")


def test_fit_reads_every_folder_and_the_pickup_uses_the_newest_calibration():
    with tempfile.TemporaryDirectory() as d:
        for name, ids in (("a", [0, 1]), ("b", [0])):
            os.mkdir(f"{d}/{name}")
            with open(f"{d}/{name}/poses.json", "w") as f:
                json.dump({"poses": [{"i": i} for i in ids]}, f)
        views = handeye_fit.load_poses([f"{d}/a", f"{d}/b"])
        assert [(os.path.basename(f), p["i"]) for f, p in views] == [("a", 0), ("a", 1), ("b", 0)]
        new, near = f"{d}/arm_left_calib_new.json", f"{d}/arm_left_calib_near.json"
        assert pick_two.newest_calib("left", d) == new            # nothing there yet: name the first pass
        for path, when in ((near, 2000), (new, 1000)):
            open(path, "w").close()
            os.utime(path, (when, when))
        assert pick_two.newest_calib("left", d) == near
        os.utime(new, (3000, 3000))                               # the camera moved and the first pass was redone
        assert pick_two.newest_calib("left", d) == new


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
