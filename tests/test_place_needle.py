"""The carry-to-needle path on made-up geometry: nothing connects. Needs numpy and scipy.

    python tests/test_place_needle.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "camera"))
import place_needle as N  # noqa: E402

FRAME = np.eye(3)                                    # x along the machine, y away from the camera, z up
NEEDLE = np.array([0.02, 0.40, 0.12])
HELD = {"left": np.array([-0.08, 0.20, 0.11]), "right": np.array([0.07, 0.19, 0.11])}


def paths():
    ahead = np.array([0.0, 1.0, 0.0])
    return N.route(HELD, NEEDLE, FRAME, ahead, 0.05)


def test_it_rises_before_going_forward_and_stays_up_until_in_front_of_the_needle():
    for arm, pts in paths().items():
        names, xyz = [n for n, _ in pts], np.array([p for _, p in pts])
        assert np.allclose(xyz[0], HELD[arm]) and names[1] == "rise"
        assert np.allclose(xyz[1][:2], xyz[0][:2]) and np.isclose(xyz[1][2], NEEDLE[2] + N.OVER)
        high = [i for i, n in enumerate(names) if n == "rise" or n.startswith("travel")]
        assert np.allclose(xyz[high, 2], NEEDLE[2] + N.OVER)
        assert xyz[:names.index("out"), 2].min() >= HELD[arm][2] - 1e-9
        assert xyz[1:, 2].min() >= NEEDLE[2] + N.SET_DOWN - 1e-9


def test_the_cloth_arrives_square_with_the_needle_inside_its_leading_edge():
    p = {arm: dict(pts) for arm, pts in paths().items()}
    left, right = p["left"]["down"], p["right"]["down"]
    held_gap = np.linalg.norm(HELD["right"] - HELD["left"])
    assert np.isclose(np.linalg.norm(right - left), held_gap)           # the cloth is neither pulled nor slackened
    across = HELD["right"] - HELD["left"]
    turn = np.arctan2(across[1], across[0])                             # how skewed the grips were to start with
    assert not np.isclose(turn, 0) and abs((right - left)[1]) < abs(across[1]) + 1e-9
    mid = (left + right) / 2
    assert np.isclose(NEEDLE[1] - mid[1], 0.05 - N.INSET, atol=1e-3)     # edge 1.5 cm beyond the needle
    assert np.isclose(mid[2], NEEDLE[2] + N.SET_DOWN)


def test_each_claw_leaves_outwards():
    for arm, pts in paths().items():
        p = dict(pts)
        outward = -1 if arm == "left" else 1
        assert (p["out"] - p["down"])[0] * outward > 0.039
        assert p["away"][2] > p["out"][2]


def test_long_moves_are_split_up():
    pts = N.fill_in([("a", np.zeros(3)), ("b", np.array([0.07, 0.0, 0.0]))])
    assert [n for n, _ in pts] == ["a", "b", "b", "b", "b"] and np.allclose(pts[-1][1], [0.07, 0, 0])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
