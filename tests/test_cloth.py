"""Hardware-free checks of cloth.py on synthetic images.

  python -m pytest tests/        or        python tests/test_cloth.py
"""

import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from cloth import COLORS, find_cloth  # noqa: E402


def scene(bgr_cloth, center=(300, 200), size=(160, 80), angle=0.0, noise=True):
    rng = np.random.default_rng(0)
    img = np.full((480, 640, 3), (170, 175, 180), np.uint8)  # grey-ish table
    if noise:
        img = np.clip(img + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)
    box = cv2.boxPoints((center, size, angle)).astype(np.int32)
    cv2.fillConvexPoly(img, box, bgr_cloth)
    return img


def test_finds_center_each_color():
    pure = {"red": (0, 0, 220), "green": (0, 200, 0), "blue": (220, 0, 0), "yellow": (0, 220, 220)}
    for name, bgr in pure.items():
        hit = find_cloth(scene(bgr), COLORS[name])
        assert hit is not None, name
        assert abs(hit.center[0] - 300) < 3 and abs(hit.center[1] - 200) < 3, (name, hit.center)
        assert abs(hit.area - 160 * 80) < 0.08 * 160 * 80, (name, hit.area)


def test_white_cloth_on_dark_table():
    img = np.full((480, 640, 3), (60, 70, 80), np.uint8)  # dark table
    cv2.fillConvexPoly(img, cv2.boxPoints(((300, 200), (160, 80), 0)).astype(np.int32), (240, 240, 240))
    hit = find_cloth(img, COLORS["white"])
    assert hit is not None
    assert abs(hit.center[0] - 300) < 3 and abs(hit.center[1] - 200) < 3


def test_white_ignores_colored_objects():
    img = np.full((480, 640, 3), (60, 70, 80), np.uint8)
    cv2.fillConvexPoly(img, cv2.boxPoints(((300, 200), (160, 80), 0)).astype(np.int32), (0, 0, 220))
    assert find_cloth(img, COLORS["white"]) is None


def test_wrong_color_finds_nothing():
    assert find_cloth(scene((0, 0, 220)), COLORS["blue"]) is None


def test_no_cloth_finds_nothing():
    img = np.full((480, 640, 3), (170, 175, 180), np.uint8)
    assert find_cloth(img, COLORS["red"]) is None


def test_ignores_tiny_speck():
    img = scene((0, 0, 220), size=(5, 5))
    assert find_cloth(img, COLORS["red"]) is None


def test_angle_of_long_side():
    for ang in (0, 30, -30, 60):
        hit = find_cloth(scene((0, 0, 220), angle=ang), COLORS["red"])
        d = (hit.angle - ang + 90) % 180 - 90
        assert abs(d) < 4, (ang, hit.angle)


def test_flags_cloth_cut_off_by_frame_edge():
    inside = find_cloth(scene((0, 0, 220), center=(300, 200)), COLORS["red"])
    assert not inside.cut_off
    edge = find_cloth(scene((0, 0, 220), center=(600, 200)), COLORS["red"])  # spills past x=640
    assert edge.cut_off
    top = find_cloth(scene((0, 0, 220), center=(300, 20)), COLORS["red"])  # spills past y=0
    assert top.cut_off


def test_picks_largest_blob():
    img = scene((0, 0, 220), center=(450, 300), size=(40, 40))
    cv2.fillConvexPoly(img, cv2.boxPoints(((150, 150), (150, 100), 0)).astype(np.int32), (0, 0, 220))
    hit = find_cloth(img, COLORS["red"])
    assert abs(hit.center[0] - 150) < 3 and abs(hit.center[1] - 150) < 3


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
