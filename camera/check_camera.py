"""Check the RealSense: list it and its stream modes, try to stream colour + depth, save a snapshot.

On macOS run with sudo (needed to take the camera from the OS driver):
    sudo camera/.venv/bin/python camera/check_camera.py [out.png]
"""
import sys
import time

import cv2
import numpy as np
import pyrealsense2 as rs

OUT = sys.argv[1] if len(sys.argv) > 1 else "check_camera.png"
I = rs.camera_info


def find_device():
    devs = rs.context().query_devices()
    print("devices:", len(devs))
    if not len(devs):
        sys.exit("no RealSense found")
    d = devs[0]
    info = {k: d.get_info(getattr(I, k)) for k in
            ["name", "serial_number", "firmware_version", "usb_type_descriptor"]
            if d.supports(getattr(I, k))}
    print(info)
    return d, info["serial_number"]


def list_profiles(dev):
    """Print the video modes per stream (deduplicated), so we know what USB 2 allows."""
    for s in dev.query_sensors():
        print("sensor:", s.get_info(I.name))
        modes = {}
        for p in s.get_stream_profiles():
            v = p.as_video_stream_profile()
            key = (p.stream_name(), str(p.format()).split(".")[-1])
            modes.setdefault(key, set()).add((v.width(), v.height(), p.fps()))
        for (name, fmt), m in sorted(modes.items()):
            m = sorted(m, reverse=True)
            print(f"  {name:10s} {fmt:6s} " + "  ".join(f"{w}x{h}@{f}" for w, h, f in m[:8])
                  + (" ..." if len(m) > 8 else ""))


def try_start(serial, attempts):
    """Try pipeline configs in order; return (pipeline, profile, label) for the first that streams."""
    for label, streams in attempts:
        pipe, cfg = rs.pipeline(), rs.config()
        cfg.enable_device(serial)
        for s in streams:
            cfg.enable_stream(*s)
        try:
            prof = pipe.start(cfg)
            pipe.wait_for_frames(5000)
            print(f"started: {label}")
            return pipe, prof, label
        except RuntimeError as e:
            print(f"failed:  {label}: {e}")
            try:
                pipe.stop()
            except RuntimeError:
                pass
            time.sleep(1.0)
    return None, None, None


def main():
    dev, serial = find_device()
    list_profiles(dev)

    D, C = rs.stream.depth, rs.stream.color
    attempts = [
        ("depth+color 640x480@15", [(D, 640, 480, rs.format.z16, 15), (C, 640, 480, rs.format.bgr8, 15)]),
        ("depth+color 424x240@15", [(D, 424, 240, rs.format.z16, 15), (C, 424, 240, rs.format.bgr8, 15)]),
        ("depth only 640x480@15", [(D, 640, 480, rs.format.z16, 15)]),
        ("color only 640x480@15", [(C, 640, 480, rs.format.bgr8, 15)]),
        ("camera default", []),
    ]
    pipe, prof, label = try_start(serial, attempts)
    if pipe is None:
        print("could not start any stream")
        return

    try:
        for _ in range(15):          # let auto-exposure settle
            fs = pipe.wait_for_frames(5000)
        t, n = time.time(), 0
        while time.time() - t < 2:
            fs = pipe.wait_for_frames(5000)
            n += 1
        print(f"fps ~{n / 2:.1f}")

        panels = []
        c = fs.get_color_frame()
        if c:
            c = np.asanyarray(c.get_data())
            if c.ndim == 3 and c.shape[2] == 3:
                panels.append(c)
            print("color", c.shape, "mean", c.reshape(-1, c.shape[-1]).mean(0).round(1))
            intr = prof.get_stream(C).as_video_stream_profile().get_intrinsics()
            print("color intrinsics:", intr)
        d = fs.get_depth_frame()
        if d:
            scale = prof.get_device().first_depth_sensor().get_depth_scale()
            d = np.asanyarray(d.get_data())
            v = d[d > 0] * scale
            if len(v):
                print(f"depth {d.shape}: {100 * len(v) / d.size:.0f}% valid, median {np.median(v):.3f} m, "
                      f"5-95% {np.percentile(v, 5):.3f}-{np.percentile(v, 95):.3f} m")
            else:
                print("depth: no valid pixels")
            far = np.percentile(d[d > 0], 98) if (d > 0).any() else 1   # colour range adapts to the scene
            dv = cv2.applyColorMap(cv2.convertScaleAbs(d, alpha=255 / far), cv2.COLORMAP_JET)
            dv[d == 0] = 0                                                 # no depth -> black
            if panels and dv.shape[:2] != panels[0].shape[:2]:
                dv = cv2.resize(dv, panels[0].shape[1::-1])
            panels.append(dv)
        if panels:
            cv2.imwrite(OUT, np.hstack(panels))
            print("saved", OUT)
    finally:
        pipe.stop()


if __name__ == "__main__":
    main()
