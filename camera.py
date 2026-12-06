"""Camera sources behind one interface, so the pick-up code doesn't care which camera is used.

  from camera import open_camera
  cam = open_camera("wrist")        # USB webcam (OpenCV): color only, depth is None
  cam = open_camera("realsense")    # Intel RealSense: color + aligned depth (meters)
  color, depth = cam.get_frame()    # color: HxWx3 uint8 BGR; depth: HxW float32 meters, or None
  cam.intrinsics                    # fx, fy, cx, cy (None until calibrated for the wrist camera)
  cam.close()

  python camera.py wrist --save frame.jpg     # grab one frame and save it
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np


@dataclass
class Intrinsics:
    fx: float
    fy: float
    cx: float
    cy: float


class Camera:
    intrinsics: Intrinsics | None = None

    def get_frame(self) -> tuple[np.ndarray, np.ndarray | None]:
        raise NotImplementedError

    def close(self) -> None:
        pass


class OpenCVCamera(Camera):
    """Plain USB webcam. No depth."""

    def __init__(self, index: int = 0, width: int = 1280, height: int = 720, warmup: int = 10,
                 flip: str = ""):
        """flip: '' (none), 'h' (mirror left-right), 'v' (upside down), 'hv' (rotate 180)."""
        import cv2

        self._flip = {"": None, "h": 1, "v": 0, "hv": -1}[flip]
        self._cap = cv2.VideoCapture(index)
        if not self._cap.isOpened():
            raise RuntimeError(f"Could not open camera {index}. On macOS, allow camera access for "
                               "the terminal app (System Settings > Privacy & Security > Camera).")
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        for _ in range(warmup):  # let auto-exposure settle
            self._cap.read()

    def get_frame(self):
        ok, frame = self._cap.read()
        if not ok or frame is None:
            raise RuntimeError("Camera returned no frame.")
        if self._flip is not None:
            import cv2

            frame = cv2.flip(frame, self._flip)
        return frame, None

    def close(self):
        self._cap.release()


class RealSenseCamera(Camera):
    """Intel RealSense: color plus depth aligned to color, depth in meters."""

    def __init__(self, width: int = 640, height: int = 480, fps: int = 30):
        import pyrealsense2 as rs

        self._rs = rs
        self._pipe = rs.pipeline()
        cfg = rs.config()
        cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        cfg.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
        profile = self._pipe.start(cfg)
        self._align = rs.align(rs.stream.color)
        self._scale = profile.get_device().first_depth_sensor().get_depth_scale()
        i = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.intrinsics = Intrinsics(i.fx, i.fy, i.ppx, i.ppy)

    def get_frame(self):
        frames = self._align.process(self._pipe.wait_for_frames())
        color = np.asanyarray(frames.get_color_frame().get_data())
        depth = np.asanyarray(frames.get_depth_frame().get_data()).astype(np.float32) * self._scale
        return color, depth

    def close(self):
        self._pipe.stop()


def open_camera(kind: str = "wrist", **kw) -> Camera:
    if kind == "wrist":
        return OpenCVCamera(**kw)
    if kind == "realsense":
        return RealSenseCamera(**kw)
    raise ValueError(f"unknown camera kind {kind!r}: use 'wrist' or 'realsense'")


if __name__ == "__main__":
    import cv2

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=["wrist", "realsense"])
    ap.add_argument("--index", type=int, default=0, help="webcam index (wrist only)")
    ap.add_argument("--save", default="frame.jpg")
    ap.add_argument("--flip", choices=["", "h", "v", "hv"], default="",
                    help="wrist camera: h = mirror left-right, v = upside down, hv = rotate 180")
    ap.add_argument("--show", action="store_true", help="live preview window (press q to quit)")
    ap.add_argument("--color", help="with --show: outline cloth of this color (see cloth.COLORS)")
    a = ap.parse_args()
    cam = open_camera(a.kind, **({"index": a.index, "flip": a.flip} if a.kind == "wrist" else {}))
    if a.show:
        from cloth import COLORS, draw, find_cloth
        try:
            while True:
                color, _ = cam.get_frame()
                if a.color:
                    color = draw(color, find_cloth(color, COLORS[a.color]))
                cv2.imshow("camera (q to quit)", color)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        finally:
            cam.close()
            cv2.destroyAllWindows()
        raise SystemExit
    try:
        color, depth = cam.get_frame()
        cv2.imwrite(a.save, color)
        print(f"saved {a.save}  color={color.shape}  depth={'none' if depth is None else depth.shape}")
    finally:
        cam.close()
