"""Find the white fabric with a wrist camera and measure its side edge on the table.

Steps (same on the real robot, with the real camera image, intrinsics and arm FK):
  1. HSV threshold for white: low saturation, high brightness. Keep the largest blob.
  2. Each fabric pixel is a ray from the camera; intersect it with the known plane
     z = table height + fabric thickness  -> fabric points in world coordinates.
  3. Side edge: the outermost fabric points (robust percentile) in a band around the grasp y.
"""

from __future__ import annotations

import cv2
import mujoco
import numpy as np

S_MAX, V_MIN = 40, 170   # OpenCV HSV scale: S, V in 0..255


def white_mask(rgb: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    mask = ((hsv[..., 1] < S_MAX) & (hsv[..., 2] > V_MIN)).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n <= 1:
        return mask.astype(bool)
    biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return labels == biggest


def pixels_to_plane(cam_pos, cam_R, fovy_deg, shape, mask, z_plane, step=2) -> np.ndarray:
    """World points where the masked pixels' rays hit the plane z = z_plane.
    Camera convention (MuJoCo/OpenGL): x right, y up, looking along -z."""
    h, w = shape
    f = 0.5 * h / np.tan(np.radians(fovy_deg) / 2)
    v, u = np.nonzero(mask[::step, ::step])
    u, v = u * step + 0.5, v * step + 0.5
    rays = np.stack([(u - w / 2) / f, -(v - h / 2) / f, -np.ones_like(u)], axis=1) @ cam_R.T
    t = (z_plane - cam_pos[2]) / rays[:, 2]
    ok = t > 0
    return cam_pos + rays[ok] * t[ok, None]


def capture(cell, renderer: mujoco.Renderer, cam: str):
    """Render a wrist camera; return image and the camera's pose + fov (what FK gives on the robot)."""
    renderer.update_scene(cell.d, camera=cam)
    rgb = renderer.render().copy()
    cid = cell.m.camera(cam).id
    return rgb, cell.d.cam_xpos[cid].copy(), cell.d.cam_xmat[cid].reshape(3, 3).copy(), float(cell.m.cam_fovy[cid])


def side_edge_x(points: np.ndarray, side: str, y_center: float, band=0.03):
    """x of the fabric's left (side='left') or right edge, from points within +/- band of y_center."""
    sel = points[np.abs(points[:, 1] - y_center) < band]
    if len(sel) < 20:
        return None
    return float(np.percentile(sel[:, 0], 1 if side == "left" else 99))


def detect_edges(cell, sides, y_center, z_plane, size=(480, 640), save_prefix=None):
    """For each arm: capture its wrist camera, find the fabric, return the side edge x."""
    renderer = mujoco.Renderer(cell.m, *size)
    out = {}
    for s in sides:
        rgb, p, R, fovy = capture(cell, renderer, f"{s}_wrist_cam")
        mask = white_mask(rgb)
        pts = pixels_to_plane(p, R, fovy, size, mask, z_plane)
        out[s] = side_edge_x(pts, s, y_center)
        if save_prefix:
            vis = rgb.copy()
            vis[mask] = (0.5 * vis[mask] + [0, 127, 0]).astype(np.uint8)
            cv2.imwrite(f"{save_prefix}_{s}.png", cv2.cvtColor(np.concatenate([rgb, vis], 1), cv2.COLOR_RGB2BGR))
    renderer.close()
    return out
