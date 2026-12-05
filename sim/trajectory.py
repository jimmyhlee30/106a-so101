import math
import numpy as np


def translate(points, delta):
    return {s: np.asarray(p) + np.asarray(delta) for s, p in points.items()}


def rotate(points, pivot, angle):
    c, s = math.cos(angle), math.sin(angle)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return {side: pivot + R @ (p - pivot) for side, p in points.items()}


def eased_samples(start, *, hz, speed, delta=None, pivot=None, angle=None):
    """Cosine-eased translation or circular pivot. Each sample is one control tick.

    speed limits peak Cartesian reference speed, not actual motor speed.
    """
    if speed <= 0 or hz <= 0:
        raise ValueError('speed and hz must be positive')
    if delta is not None:
        delta = np.asarray(delta, float)
        length = np.linalg.norm(delta)
        at = lambda a: translate(start, a * delta)
    else:
        pivot = np.asarray(pivot, float)
        length = abs(angle) * max(np.linalg.norm((p - pivot)[:2]) for p in start.values())
        at = lambda a: rotate(start, pivot, a * angle)
    n = max(1, math.ceil(max(0.4, math.pi * length / (2 * speed)) * hz))
    for i in range(1, n + 1):
        yield at(0.5 - 0.5 * math.cos(math.pi * i / n))
