"""A steady depth picture of the empty scene ("background"), and live change detection against it.

Single RealSense depth frames flicker and have holes (black table, glossy machine). So:
  1. capture: stack ~3 s of frames; per pixel take the median of the valid readings and measure
     how much that pixel jitters (MAD). Pixels that rarely read are marked unknown (0).
  2. update: a pixel is "changed" (arm, fabric, hand) only if it's closer than the background by
     more than its own noise. Unchanged pixels show the steady background; changed pixels show the
     live value, lightly smoothed over time.
  3. unchanged pixels keep nudging the background slowly, so slow drift doesn't build up.

Depths are in metres; 0 means no reading.
"""
import time

import cv2
import numpy as np

MIN_VALID_FRACTION = 0.3     # a pixel needs readings in >= 30% of the capture frames
NOISE_FLOOR_M = 0.003        # never trust a change smaller than 3 mm ...
NOISE_REL = 0.01             # ... or 1% of the distance
NOISE_SIGMAS = 4.0           # change threshold = max(floor, rel * z, 4 sigma of that pixel)
MIN_BLOB_PX = 150            # ignore changed specks smaller than this (at 1280x720)


class DepthBackground:
    def __init__(self):
        self.bg = None            # background depth (m), 0 = unknown
        self.sigma = None         # per-pixel noise (m)
        self.valid_frac = None
        self.captured_at = None
        self._frames = None
        self._live = None         # smoothed live depth for changed pixels
        self.changed = None       # last change mask (bool)

    # ---- capture -------------------------------------------------------------------------
    @property
    def capturing(self):
        return self._frames is not None

    def start_capture(self):
        self._frames = []

    def add_frame(self, depth):
        self._frames.append(depth.astype(np.float16))   # half the memory; mm-level precision kept

    def finish_capture(self):
        stack = np.stack(self._frames).astype(np.float32)
        self._frames = None
        n = len(stack)
        valid = stack > 0
        self.valid_frac = valid.mean(0).astype(np.float32)
        stack[~valid] = np.nan
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                med = np.nanmedian(stack, axis=0)
                mad = np.nanmedian(np.abs(stack - med), axis=0)
        ok = (self.valid_frac >= MIN_VALID_FRACTION) & np.isfinite(med)
        self.bg = np.where(ok, med, 0).astype(np.float32)
        self.sigma = np.where(ok, 1.4826 * np.nan_to_num(mad), 0).astype(np.float32)
        self.captured_at = time.time()
        self._live = None
        return {"frames": n, "known_pct": 100 * ok.mean(),
                "median_noise_mm": 1000 * float(np.median(self.sigma[ok])) if ok.any() else float("nan")}

    # ---- live ----------------------------------------------------------------------------
    def threshold(self):
        return np.maximum(np.maximum(NOISE_FLOOR_M, NOISE_REL * self.bg), NOISE_SIGMAS * self.sigma)

    def update(self, depth, live_alpha=0.5, bg_alpha=0.02, hold_frames=5):
        """Return (fused depth, changed mask). Call once per frame after a capture."""
        if self.bg is None or depth.shape != self.bg.shape:
            return depth, np.zeros(depth.shape, bool)
        # live depth with holes bridged: smooth valid readings, hold the last one for a few frames
        valid = depth > 0
        if self._live is None:
            self._live, self._age = depth.copy(), np.zeros(depth.shape, np.uint8)
        close = valid & (self._live > 0) & (np.abs(depth - self._live) < 0.02)
        self._live = np.where(close, (1 - live_alpha) * self._live + live_alpha * depth,
                              np.where(valid, depth, self._live)).astype(np.float32)
        self._age = np.where(valid, 0, np.minimum(self._age.astype(np.int16) + 1, 255)).astype(np.uint8)
        self._live[self._age > hold_frames] = 0
        live = self._live
        have = live > 0

        known = self.bg > 0
        thr = self.threshold()
        closer = have & known & (self.bg - live > thr)          # something new in front
        new_area = have & ~known & (self.valid_frac < 0.05)      # reading where background never had one
        changed = (closer | new_area).astype(np.uint8)
        # drop specks: keep connected blobs only
        changed = cv2.morphologyEx(changed, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(changed, connectivity=8)
        big = np.zeros(n, bool)
        big[1:] = stats[1:, cv2.CC_STAT_AREA] >= MIN_BLOB_PX * depth.size / (1280 * 720)
        changed = big[lab]
        # a little growth so blob edges (flying pixels) count as changed too
        changed = cv2.dilate(changed.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)

        fused = np.where(changed, live, self.bg).astype(np.float32)

        # slow background adaptation where the scene agrees with it
        agree = valid & known & ~changed & (np.abs(depth - self.bg) < thr)
        self.bg[agree] += bg_alpha * (depth[agree] - self.bg[agree])

        self.changed = changed
        return fused, changed

    # ---- persistence ---------------------------------------------------------------------
    def save(self, path):
        np.savez_compressed(path, bg=self.bg.astype(np.float16), sigma=self.sigma.astype(np.float16),
                            valid_frac=self.valid_frac.astype(np.float16), captured_at=self.captured_at)

    def load(self, path, shape=None):
        z = np.load(path)
        if shape is not None and z["bg"].shape != tuple(shape):
            return False
        self.bg, self.sigma = z["bg"].astype(np.float32), z["sigma"].astype(np.float32)
        self.valid_frac, self.captured_at = z["valid_frac"].astype(np.float32), float(z["captured_at"])
        return True
