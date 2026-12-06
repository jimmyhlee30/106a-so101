"""Find a piece of cloth in a color image by its color.

  from cloth import find_cloth, COLORS
  hit = find_cloth(color_bgr, COLORS["red"])
  hit.center     # (u, v) pixel of the cloth's center
  hit.area       # pixels
  hit.angle      # orientation of the long side, degrees (use it to rotate the wrist)
  hit.mask       # binary mask of the cloth

  python cloth.py frame.jpg --color red --out found.jpg    # run on a saved image
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import cv2
import numpy as np

# HSV ranges (OpenCV: H 0-179, S/V 0-255). A list = several ranges ORed together (red wraps around).
COLORS = {
    "red": [((0, 100, 60), (10, 255, 255)), ((170, 100, 60), (179, 255, 255))],
    "orange": [((10, 100, 80), (22, 255, 255))],
    "yellow": [((22, 90, 80), (35, 255, 255))],
    "green": [((36, 70, 50), (85, 255, 255))],
    "blue": [((95, 90, 50), (130, 255, 255))],
    "purple": [((130, 60, 50), (160, 255, 255))],
    # White has no hue: bright + unsaturated. Needs a table that is darker or clearly colored,
    # and not glare; tune V's lower bound (200) to the lighting if the table is picked up.
    "white": [((0, 0, 200), (179, 45, 255))],
}


@dataclass
class Cloth:
    center: tuple[float, float]
    area: float
    angle: float
    box: np.ndarray
    mask: np.ndarray
    cut_off: bool = False  # blob touches the image edge: part of the cloth is out of frame, center is biased


def color_mask(bgr: np.ndarray, ranges) -> np.ndarray:
    hsv = cv2.cvtColor(cv2.GaussianBlur(bgr, (5, 5), 0), cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in ranges:
        mask |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)    # drop speckle
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)   # fill small holes


def find_cloth(bgr: np.ndarray, ranges, min_area: float = 400.0) -> Cloth | None:
    """Largest blob in the color range, or None if nothing big enough."""
    mask = color_mask(bgr, ranges)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(c)
    if area < min_area:
        return None
    (cx, cy), (w, h), ang = cv2.minAreaRect(c)
    if w < h:  # report the angle of the long side
        ang += 90.0
    blob = np.zeros_like(mask)
    cv2.drawContours(blob, [c], -1, 255, -1)
    x, y, bw, bh = cv2.boundingRect(c)
    H, W = mask.shape
    cut_off = x <= 1 or y <= 1 or x + bw >= W - 1 or y + bh >= H - 1
    return Cloth((cx, cy), float(area), float(((ang + 90) % 180) - 90), cv2.boxPoints(((cx, cy), (w, h), ang)),
                 blob, cut_off)


def draw(bgr: np.ndarray, hit: Cloth | None) -> np.ndarray:
    out = bgr.copy()
    if hit is not None:
        cv2.polylines(out, [hit.box.astype(np.int32)], True, (0, 255, 0), 2)
        col = (0, 0, 255) if hit.cut_off else (0, 255, 0)  # red = cut off by the frame edge
        cv2.polylines(out, [hit.box.astype(np.int32)], True, col, 2)
        cv2.circle(out, (int(hit.center[0]), int(hit.center[1])), 6, col, -1)
        if hit.cut_off:
            cv2.putText(out, "CUT OFF: move camera back", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image")
    ap.add_argument("--color", choices=sorted(COLORS), required=True)
    ap.add_argument("--out", default="found.jpg")
    a = ap.parse_args()
    img = cv2.imread(a.image)
    if img is None:
        raise SystemExit(f"can't read {a.image}")
    hit = find_cloth(img, COLORS[a.color])
    if hit is None:
        raise SystemExit("no cloth found")
    cv2.imwrite(a.out, draw(img, hit))
    print(f"center=({hit.center[0]:.0f},{hit.center[1]:.0f}) area={hit.area:.0f} angle={hit.angle:.0f}deg -> {a.out}")
