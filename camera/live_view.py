"""Live browser view of the RealSense: 3D point cloud (real colours), colour + depth images, AprilTags.

    .venv/bin/python live_view.py [--port 8080]

Then open http://<this-machine>:8080 (e.g. http://dwijen.local:8080) from any computer on the network.
Use it to aim the camera and place the AprilTag sheet: the panel says which tags are visible.

3D frame: the camera sits at the origin looking down (-z), image "up" is +y, so a table under the
camera appears roughly flat below it.
"""
import argparse
import os
import time

import cv2
import numpy as np
import pyrealsense2 as rs
import viser

import cloth
import cloth_markers
import needle
from depth_model import DepthBackground
from rs_camera import Camera

TAG_DICT = cv2.aruco.DICT_APRILTAG_25h9      # the family on apriltags.pdf
CAM_TO_VIEW = (0.0, 1.0, 0.0, 0.0)           # 180 deg about x: camera looks down, image up = +y
BG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "background.npz")
CAPTURE_TRIGGER = "/tmp/sewing_capture_bg"
LATEST = "/tmp/sewing_latest_"               # + color.png / depth.npy (metres), rewritten every second


def ray_grid(intr, step):
    """Unit-depth rays for every `step`-th pixel, using the camera's own lens model."""
    us, vs = np.arange(0, intr.width, step), np.arange(0, intr.height, step)
    rays = np.array([[rs.rs2_deproject_pixel_to_point(intr, [float(u), float(v)], 1.0) for u in us]
                     for v in vs], np.float32)
    return rays, vs, us


def colorize_depth(depth, near, far):
    d = np.clip((depth - near) / max(far - near, 1e-3), 0, 1)
    img = cv2.applyColorMap((255 * (1 - d)).astype(np.uint8), cv2.COLORMAP_TURBO)  # red = near
    img[depth <= 0] = 0
    return img


def draw_tags(img, corners, ids):
    """Outline each tag; label with its ID and size in pixels (big sheet tags vs small ones)."""
    if ids is None:
        return
    for c, i in zip(corners, ids.ravel()):
        pts = c.reshape(4, 2).astype(int)
        cv2.polylines(img, [pts], True, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.circle(img, tuple(pts[0]), 4, (0, 0, 255), -1)             # tag's first corner
        cv2.putText(img, str(i), tuple(pts.mean(0).astype(int) + [-8, 8]),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2, cv2.LINE_AA)


def cloth_text(det):
    if det is None:
        return "No cloth found"
    lines = []
    for sd in ("left", "right"):
        p = det["pinch"].get(sd)
        if p is None:
            lines.append(f"{sd}: corner not found")
            continue
        if "tag" in p:
            src = f"edge by tag {p['tag']}, {p['how']}"
        else:
            src = f"corner by tag {p['tag_id']}" if p.get("tag_id") is not None else "far corner"
        txt = f"{sd} ({src}): pinch at pixel ({p['pinch_px'][0]:.0f}, {p['pinch_px'][1]:.0f})"
        if p.get("p_cam") is not None:
            x, y, z = 100 * p["p_cam"]
            txt += f", camera ({x:.1f}, {y:.1f}, {z:.1f}) cm"
        lines.append(txt)
    return "  \n".join(lines)


def needle_status(tracker, res):
    if tracker is None:
        return "Needle: no reference set (needle.py set)"
    if "px" not in res:
        return "Needle: **not found**"
    u, v = res["px"]
    txt = f"Needle: **{'found' if res['ok'] else 'last seen'}** at pixel ({u:.0f}, {v:.0f})"
    if res.get("p_cam") is not None:
        x, y, z = 100 * res["p_cam"]
        txt += f", camera frame ({x:.1f}, {y:.1f}, {z:.1f}) cm"
    return txt + f" · {res.get('inliers', 0)} matched features"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=int, default=15)
    args = ap.parse_args()

    # USB 3 allows 1280x720@15; on USB 2 fall back to slower / smaller modes
    for w, h, f in [(args.width, args.height, args.fps), (1280, 720, 5), (848, 480, 10), (640, 480, 15)]:
        try:
            cam = Camera(w, h, f)
            print(f"camera: {w}x{h} @ {f} fps", flush=True)
            break
        except RuntimeError as e:
            print(f"camera: {w}x{h} @ {f} fps not available ({e})", flush=True)
    else:
        raise SystemExit("could not open the camera")
    intr = cam.intr
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(TAG_DICT))
    tracker = None
    if os.path.exists(os.path.join(needle.REF_DIR, "ref.json")):
        try:
            tracker = needle.NeedleTracker()
        except Exception as e:                        # e.g. reference taken at another resolution
            print("needle tracker off:", e, flush=True)
    needle_res, needle_t = {"ok": False}, 0.0
    bgm = DepthBackground()
    if os.path.exists(BG_PATH) and bgm.load(BG_PATH, (intr.height, intr.width)):
        print("loaded background from", BG_PATH, flush=True)
    capture = {"requested": False, "t0": 0.0, "info": None}

    server = viser.ViserServer(host="0.0.0.0", port=args.port, label="Sewing cell camera")
    server.scene.set_up_direction("+z")
    server.scene.add_frame("/camera", show_axes=False, wxyz=CAM_TO_VIEW)
    fov = 2 * np.arctan(intr.height / (2 * intr.fy))
    frustum = server.scene.add_camera_frustum("/camera/frustum", fov=fov, aspect=intr.width / intr.height,
                                              scale=0.08, color=(255, 120, 0))
    server.scene.add_frame("/camera/axes", axes_length=0.05, axes_radius=0.002)
    pinch_balls = {sd: server.scene.add_icosphere(f"/camera/pinch_{sd}", radius=0.008, color=col, visible=False)
                   for sd, col in (("left", (255, 200, 0)), ("right", (0, 120, 255)))}
    needle_ball = server.scene.add_icosphere("/camera/needle", radius=0.006, color=(255, 0, 0), visible=False)
    cloud = server.scene.add_point_cloud("/camera/cloud", np.zeros((1, 3)), np.zeros((1, 3), np.uint8),
                                         point_size=0.003)

    with server.gui.add_folder("Status"):
        status = server.gui.add_markdown("starting…")
    with server.gui.add_folder("Images"):
        color_img = server.gui.add_image(np.zeros((90, 160, 3), np.uint8), label="Colour + AprilTags", format="jpeg")
        depth_img = server.gui.add_image(np.zeros((90, 160, 3), np.uint8), label="Depth (red = near)", format="jpeg")
    with server.gui.add_folder("Settings"):
        near = server.gui.add_slider("Depth near (m)", 0.05, 1.0, 0.01, 0.10)
        far = server.gui.add_slider("Depth far (m)", 0.2, 2.5, 0.05, 1.00)
        step = server.gui.add_slider("Cloud: every Nth pixel", 2, 8, 1, 4)
        psize = server.gui.add_slider("Point size (mm)", 1, 10, 0.5, 3)
        show_img_in_3d = server.gui.add_checkbox("Colour image on frustum", True)
        rs_filters = server.gui.add_checkbox("RealSense smoothing filters", True)
    with server.gui.add_folder("Cloth"):
        cloth_on = server.gui.add_checkbox("Detect cloth corners", True)
        pinch_inset = server.gui.add_slider("Pinch: inside the corner (cm)", 0.0, 5.0, 0.5, 1.5)
        cloth_far = server.gui.add_slider("Ignore white farther than (m)", 0.3, 1.5, 0.05, 0.65)
        cloth_status = server.gui.add_markdown("")
    with server.gui.add_folder("Background"):
        bg_status = server.gui.add_markdown("")
        bg_secs = server.gui.add_slider("Capture length (s)", 1, 10, 0.5, 3)
        bg_button = server.gui.add_button("Capture background (keep the scene still)")
        view_mode = server.gui.add_dropdown("Depth shown", ("steady (background + changes)", "live (raw)", "background only"))
        tint = server.gui.add_checkbox("Tint changed areas (magenta)", True)

    @bg_button.on_click
    def _(_):
        capture["requested"] = True

    def bg_text():
        if bgm.capturing:
            return f"**Capturing…** {len(bgm._frames)} frames, keep everything still"
        if bgm.bg is None:
            return "No background yet: clear the scene and press the button."
        age = (time.time() - bgm.captured_at) / 60
        txt = f"Background from {age:.0f} min ago, {100 * (bgm.bg > 0).mean():.0f}% of pixels known"
        if capture["info"]:
            i = capture["info"]
            txt += f" ({i['frames']} frames, typical noise {i['median_noise_mm']:.1f} mm)"
        if bgm.changed is not None:
            txt += f"  \nChanged now: **{100 * bgm.changed.mean():.1f}%** of the image"
        return txt

    grids = {}
    t_last, n = time.time(), 0
    rate = 0.0
    print(f"viewer at http://0.0.0.0:{args.port}  (e.g. http://dwijen.local:{args.port})", flush=True)
    try:
        while True:
            cam.use_filters = rs_filters.value
            color, depth = cam.grab()
            rgb = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)

            # background capture / change detection
            changed = None
            if os.path.exists(CAPTURE_TRIGGER):          # `touch /tmp/sewing_capture_bg` also starts one
                os.remove(CAPTURE_TRIGGER)
                capture["requested"] = True
            if capture["requested"]:
                capture["requested"], capture["t0"] = False, time.time()
                bgm.start_capture()
            if bgm.capturing:
                bgm.add_frame(depth)
                if time.time() - capture["t0"] >= bg_secs.value:
                    bg_status.content = "**Computing background…**"
                    capture["info"] = bgm.finish_capture()
                    bgm.save(BG_PATH)
                    print("background captured:", capture["info"], flush=True)
                view_depth = depth
            elif bgm.bg is not None and view_mode.value != "live (raw)":
                fused, changed = bgm.update(depth)
                view_depth = fused if view_mode.value.startswith("steady") else bgm.bg
            else:
                view_depth = depth

            # 3D cloud from a subsampled pixel grid
            s = int(step.value)
            if s not in grids:
                grids[s] = ray_grid(intr, s)
            rays, vs, us = grids[s]
            d = view_depth[np.ix_(vs, us)]
            ok = (d > near.value) & (d < far.value)
            cloud.points = (rays[ok] * d[ok][:, None]).astype(np.float32)
            cloud.colors = rgb[np.ix_(vs, us)][ok]
            cloud.point_size = psize.value / 1000

            # AprilTags
            gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
            corners, ids, _ = detector.detectMarkers(gray)
            annotated = color.copy()
            draw_tags(annotated, corners, ids)
            if tracker is not None and color.shape[:2] == tracker.ref_shape and time.time() - needle_t > 0.5:
                needle_t = time.time()                  # SIFT is slow-ish: twice a second is plenty
                needle_res = tracker.locate(color, view_depth, cam.pixels_to_rays)
                if needle_res.get("p_cam") is not None:
                    needle_ball.position = tuple(float(x) for x in needle_res["p_cam"])
                    needle_ball.visible = True
            cloth_det = None
            if cloth_on.value:
                toward = needle_res["px"] if "px" in needle_res else None
                tags = [] if ids is None else list(zip(ids.ravel(), corners))
                if os.path.exists(cloth_markers.LAYOUT_PATH):    # 4 known tags on the cloth
                    cloth_det = cloth_markers.detect(color, view_depth, intr.fx, pinch_inset.value / 100,
                                                     cloth_far.value)
                else:
                    cloth_det = cloth.detect(color, view_depth, intr.fx, cloth_far.value,
                                             pinch_inset.value / 100, toward, tags)
                for sd in ("left", "right"):
                    pp = cloth_det["pinch"].get(sd) if cloth_det else None
                    if pp is not None:
                        z = cloth.px_per_m(view_depth, pp["pinch_px"], intr.fx)
                        pp["p_cam"] = cam.pixels_to_rays(pp["pinch_px"])[0] * (intr.fx / z) if z else None
                    ok3 = pp is not None and pp.get("p_cam") is not None
                    if ok3:
                        pinch_balls[sd].position = tuple(float(x) for x in pp["p_cam"])
                    pinch_balls[sd].visible = ok3
            else:
                for b in pinch_balls.values():
                    b.visible = False
            if changed is not None and tint.value and changed.any():
                annotated[changed] = (0.55 * annotated[changed] + 0.45 * np.array([255, 0, 255])).astype(np.uint8)
            if tracker is not None:
                needle.draw(annotated, needle_res, tracker)
            if cloth_on.value:
                (cloth_markers.draw if cloth_det and "tags" in cloth_det else cloth.draw)(annotated, cloth_det)

            small = lambda im: cv2.resize(im, (640, int(640 * im.shape[0] / im.shape[1])), interpolation=cv2.INTER_AREA)
            color_img.image = cv2.cvtColor(small(annotated), cv2.COLOR_BGR2RGB)
            depth_img.image = cv2.cvtColor(small(colorize_depth(view_depth, near.value, far.value)), cv2.COLOR_BGR2RGB)
            if show_img_in_3d.value:
                frustum.image = cv2.cvtColor(small(annotated), cv2.COLOR_BGR2RGB)

            n += 1
            if time.time() - t_last > 1.0:
                rate, n, t_last = n / (time.time() - t_last), 0, time.time()
                bg_status.content = bg_text()
                cloth_status.content = cloth_text(cloth_det) if cloth_on.value else "off"
                # latest frame for other scripts (the viewer owns the camera while it runs)
                cv2.imwrite(LATEST + "color.tmp.png", color)
                np.save(LATEST + "depth.tmp.npy", depth.astype(np.float16))
                os.replace(LATEST + "color.tmp.png", LATEST + "color.png")
                os.replace(LATEST + "depth.tmp.npy", LATEST + "depth.npy")
                h, w = depth.shape
                centre = depth[h // 2 - 10:h // 2 + 10, w // 2 - 10:w // 2 + 10]
                centre = np.median(centre[centre > 0]) if (centre > 0).any() else float("nan")
                tag_list = sorted(ids.ravel().tolist()) if ids is not None else []
                sizes = [np.mean(np.linalg.norm(c.reshape(4, 2) - np.roll(c.reshape(4, 2), 1, 0), axis=1))
                         for c in corners] if ids is not None else []
                big = sum(sz >= 0.75 * max(sizes) for sz in sizes) if sizes else 0   # sheet has 2 cm and 1 cm tags
                status.content = (
                    f"**{rate:.1f} fps** at {intr.width}x{intr.height} · {len(server.get_clients())} viewer(s)  \n"
                    f"Distance at image centre: **{centre:.3f} m**  \n"
                    f"AprilTags seen: **{len(tag_list)}** (large ≈ {big}, small ≈ {len(tag_list) - big})  \n"
                    f"IDs: {tag_list if tag_list else '—'}  \n"
                    + needle_status(tracker, needle_res))
    except KeyboardInterrupt:
        pass
    finally:
        cam.close()


if __name__ == "__main__":
    main()
