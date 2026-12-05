"""Shared RealSense helpers: open the camera, grab aligned colour + depth, pixel <-> ray.

On macOS anything that opens the camera must run with sudo.
"""
import time

import numpy as np
import pyrealsense2 as rs

WIDTH, HEIGHT, FPS = 640, 480, 15   # what works at USB 2; raise once on USB 3


class Camera:
    def __init__(self, width=WIDTH, height=HEIGHT, fps=FPS, depth=True, retries=3):
        devs = rs.context().query_devices()
        if not len(devs):
            raise RuntimeError("no RealSense found")
        self.serial = devs[0].get_info(rs.camera_info.serial_number)
        cfg = rs.config()
        cfg.enable_device(self.serial)
        cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        if depth:
            cfg.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
        self.pipe = rs.pipeline()
        for i in range(retries):          # opening is occasionally flaky (macOS, after a replug)
            try:
                self.profile = self.pipe.start(cfg)
                break
            except RuntimeError:
                if i == retries - 1:
                    raise
                # A replugged D405 can come up stuck on USB 2 or give I/O errors; a hardware reset
                # brings it back (on USB 3 if the cable allows).
                devs = rs.context().query_devices()
                if len(devs):
                    devs[0].hardware_reset()
                time.sleep(8.0)
        self.align = rs.align(rs.stream.color) if depth else None
        # RealSense's recommended chain: work in disparity, smooth spatially, then over time.
        # Temporal only reuses history where the change is small (delta), so real motion still shows.
        self.use_filters = depth
        self._to_disp, self._to_depth = rs.disparity_transform(True), rs.disparity_transform(False)
        self._spatial = rs.spatial_filter()          # edge-preserving smoothing + small hole fill
        self._spatial.set_option(rs.option.holes_fill, 1)
        self._temporal = rs.temporal_filter()
        self._temporal.set_option(rs.option.filter_smooth_alpha, 0.4)
        self._temporal.set_option(rs.option.filter_smooth_delta, 20)
        self.depth_scale = (self.profile.get_device().first_depth_sensor().get_depth_scale()
                            if depth else None)
        self.intr = self.profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        for _ in range(15):               # let auto-exposure settle
            self.pipe.wait_for_frames(5000)

    def grab(self):
        """Return (color BGR uint8, depth in metres float32 aligned to colour, or None)."""
        fs = self.pipe.wait_for_frames(5000)
        if self.align:
            fs = self.align.process(fs)
        color = np.asanyarray(fs.get_color_frame().get_data()).copy()
        depth = None
        if self.align:
            d = fs.get_depth_frame()
            if self.use_filters:
                d = self._to_depth.process(self._temporal.process(self._spatial.process(self._to_disp.process(d))))
            depth = np.asanyarray(d.get_data()).astype(np.float32) * self.depth_scale
        return color, depth

    def pixels_to_rays(self, px):
        """Pixels (N,2) -> unit-depth rays (N,3) in the colour camera frame, using the camera's own
        lens model (RealSense 'inverse Brown-Conrady', which OpenCV doesn't implement)."""
        return np.array([rs.rs2_deproject_pixel_to_point(self.intr, [float(u), float(v)], 1.0)
                         for u, v in np.asarray(px, float).reshape(-1, 2)])

    def ray_to_pixel(self, pts):
        """Camera-frame points (N,3) -> pixels (N,2)."""
        return np.array([rs.rs2_project_point_to_pixel(self.intr, [float(c) for c in p])
                         for p in np.asarray(pts, float).reshape(-1, 3)])

    def close(self):
        self.pipe.stop()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()
