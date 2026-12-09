"""Stream a camera to a web page (MJPEG over HTTP). Works headless, e.g. on a Jetson with no monitor.

  python camera_stream.py --probe                 # try /dev/video0..9, report which give images
  python camera_stream.py --device 4 --port 8091  # then open http://<host>:8091 in a browser

Read-only use of the camera: it only captures frames. Ctrl-C stops it.
For a RealSense (e.g. D405) without pyrealsense2, the color image comes from one of its V4L2 nodes;
use --probe to find it.
"""
import argparse
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2

PAGE = b"""<!doctype html><html><head><meta charset=utf-8><title>Camera</title>
<style>body{margin:0;background:#111;color:#ddd;font:14px system-ui;text-align:center}
img{max-width:100vw;max-height:92vh}</style></head>
<body><p>live camera &middot; <a style="color:#9cf" href="/snapshot.jpg">snapshot</a></p>
<img src="/stream.mjpg"></body></html>"""


def probe(max_index=10):
    for i in range(max_index):
        cap = cv2.VideoCapture(i, cv2.CAP_V4L2)
        if not cap.isOpened():
            continue
        ok, frame = False, None
        for _ in range(5):
            ok, frame = cap.read()
            if ok:
                break
        cap.release()
        if ok and frame is not None:
            ch = 1 if frame.ndim == 2 else frame.shape[2]
            spread = float(frame.std())
            print(f"/dev/video{i}: {frame.shape[1]}x{frame.shape[0]}, {ch} channel(s), "
                  f"mean {frame.mean():.0f}, spread {spread:.0f}", flush=True)
        else:
            print(f"/dev/video{i}: opens but gives no frames", flush=True)


class Grabber:
    """One background thread reads the camera; every viewer gets the latest JPEG."""

    def __init__(self, device, width, height, quality):
        self.cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
        if width and height:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if not self.cap.isOpened():
            raise SystemExit(f"cannot open {device if isinstance(device, str) else f'/dev/video{device}'}")
        self.quality = quality
        self.jpeg = None
        self.cond = threading.Condition()
        self.running = True
        threading.Thread(target=self.loop, daemon=True).start()

    def loop(self):
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.05)
                continue
            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
            if ok:
                with self.cond:
                    self.jpeg = buf.tobytes()
                    self.cond.notify_all()

    def latest(self, timeout=2.0):
        with self.cond:
            self.cond.wait(timeout)
            return self.jpeg


def make_handler(grabber):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.end_headers()
                self.wfile.write(PAGE)
            elif self.path == "/snapshot.jpg":
                jpg = grabber.latest()
                if jpg is None:
                    self.send_error(503, "no frame yet")
                    return
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.end_headers()
                self.wfile.write(jpg)
            elif self.path == "/stream.mjpg":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    while True:
                        jpg = grabber.latest()
                        if jpg is None:
                            continue
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass
            else:
                self.send_error(404)

    return Handler


def device_arg(text):
    """A camera is a number (N in /dev/videoN) or a device path; paths are resolved so by-id links work."""
    return int(text) if text.isdigit() else os.path.realpath(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probe", action="store_true", help="list which /dev/videoN give images, then exit")
    ap.add_argument("--device", type=device_arg, default=0,
                    help="N in /dev/videoN, or a path such as /dev/v4l/by-id/usb-...-video-index0; resolved when the stream starts, so a restart finds the camera after a replug")
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--width", type=int, default=0)
    ap.add_argument("--height", type=int, default=0)
    ap.add_argument("--quality", type=int, default=80, help="JPEG quality 1-100")
    a = ap.parse_args()
    if a.probe:
        probe()
        return
    g = Grabber(a.device, a.width, a.height, a.quality)
    srv = ThreadingHTTPServer(("0.0.0.0", a.port), make_handler(g))
    print(f"streaming {a.device if isinstance(a.device, str) else f'/dev/video{a.device}'} on http://0.0.0.0:{a.port}  (Ctrl-C to stop)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        g.running = False
        srv.server_close()
        g.cap.release()
        print("stopped", flush=True)


if __name__ == "__main__":
    main()
