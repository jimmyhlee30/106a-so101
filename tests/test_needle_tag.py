"""The tag 9 needle finder on made-up scenes: nothing connects. Needs numpy and cv2.

    python tests/test_needle_tag.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "camera"))
import needle_tag as N  # noqa: E402

V, U = np.mgrid[0:720, 0:1280]
RAYS = np.stack([(U - N.CX) / N.FX, (V - N.CY) / N.FY, np.ones_like(U, float)], -1)


def scene(R, t):
    """A machine seen from somewhere: its face holds a 3 cm marker, and 11 cm below it, a plate set back 4 cm.
    (R, t) places the machine in the camera frame. Returns (marker corner pixels, depth, needle point)."""
    corners = np.array([[-.015, -.015, 0], [.015, -.015, 0], [.015, .015, 0], [-.015, .015, 0]]) @ R.T + t
    needle = R @ [0.02, 0.11, 0.04] + t
    depth = np.zeros((720, 1280), np.float32)
    n = R[:, 2]
    for point, mask in ((t, V < N.pixel(needle)[1] - 45), (needle, V >= N.pixel(needle)[1] - 45)):
        z = (n @ point) / (RAYS @ n)
        depth[mask] = z[mask]
    return np.array([N.pixel(p) for p in corners]), depth, needle


def turned(ax, ay, az):
    import cv2

    return cv2.Rodrigues(np.array([ax, ay, az], float))[0]


def test_the_point_follows_the_marker_when_the_view_changes():
    corners, depth, needle = scene(turned(0.1, -0.05, 0.02), np.array([-0.02, -0.17, 0.55]))
    R, t = N.tag_pose(corners, depth)
    in_tag = R.T @ (N.point_at(depth, *N.pixel(needle)) - t)
    for view in (turned(0.25, 0.1, -0.1), turned(-0.1, -0.2, 0.15)):
        corners, depth, needle = scene(view, np.array([0.04, -0.12, 0.62]))
        R, t = N.tag_pose(corners, depth)
        assert np.linalg.norm(R @ in_tag + t - needle) < 0.001


def test_holes_and_stray_depth_on_the_marker_do_not_tilt_it():
    corners, depth, needle = scene(turned(0.15, 0.0, 0.0), np.array([0.0, -0.15, 0.55]))
    R0, t0 = N.tag_pose(corners, depth)
    rng = np.random.default_rng(0)
    bad = depth.copy()
    bad[rng.random(bad.shape) < 0.05] = 0.0
    bad[rng.random(bad.shape) < 0.05] += 0.08
    R, t = N.tag_pose(corners, bad)
    assert np.linalg.norm(t - t0) < 0.001 and np.linalg.norm(R - R0) < 0.02


def test_no_depth_or_no_marker_is_refused():
    corners, depth, needle = scene(np.eye(3), np.array([0.0, -0.15, 0.55]))
    for fn in (lambda: N.tag_pose(corners, np.zeros_like(depth)),
               lambda: N.point_at(np.zeros_like(depth), 640, 205),
               lambda: N.corners_in(np.zeros((720, 1280, 3), np.uint8))):
        try:
            fn()
        except RuntimeError:
            continue
        raise AssertionError("accepted")


def test_set_and_find_work_together():
    corners, depth, needle = scene(turned(0.1, 0.1, 0.0), np.array([0.0, -0.15, 0.55]))
    in_tag = N.remember(corners, depth, N.pixel(needle))
    assert np.linalg.norm(N.locate(corners, depth, in_tag) - needle) < 0.001


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
