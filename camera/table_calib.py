"""Where the table is, from the AprilTag sheet lying on it (layout in tag_sheet_layout.json).

IDs repeat (the sheet has big and small tags 0-8, and a tag 9 is also stuck on the machine), so
detections are matched to the sheet by geometry: try each detection as each same-ID sheet tag,
map the rest through the implied homography, keep the hypothesis most tags agree with. Detections
that don't fit the sheet are returned as "other" tags (e.g. the machine tag).

The sheet is printed on A4 at 100%, so sizes come straight from the PDF (big tags 19.96 mm).
The depth camera is only used as a cross-check (depth_check ~ 1.0 means the two agree).

Table frame (metres): origin at the page's top-left corner, x along the top edge to the right,
y toward the top edge (y = -page_down), z up out of the table.
"""
import json
import os

import cv2
import numpy as np

from calibrate import board_to_table, solve_pose

HERE = os.path.dirname(os.path.abspath(__file__))
LAYOUT = os.path.join(HERE, "tag_sheet_layout.json")
CALIB = os.path.join(HERE, "camera_table.json")
MATCH_TOL = 0.08      # in normalised image units (~50 px at 1280x720): generous, IDs must also match


class TagSheet:
    def __init__(self, path=LAYOUT):
        with open(path) as f:
            lay = json.load(f)
        self.tags = lay["tags"]
        self.page_mm = lay["page_mm"]
        self.corners_m = [np.array(t["corners_mm"]) / 1000 for t in self.tags]      # page coords (x right, y down)

    def match(self, ids, rays):
        """ids: (N,) detected IDs; rays: (N,4,3) unit-depth rays of each detection's corners.
        Returns (pairs [(det_idx, sheet_idx)], other det indices)."""
        norm = [r[:, :2] / r[:, 2:] for r in rays]
        best = []
        for i, d in enumerate(ids):
            for j, t in enumerate(self.tags):
                if t["id"] != d:
                    continue
                H, _ = cv2.findHomography(self.corners_m[j][:, :2].astype(np.float32), norm[i].astype(np.float32))
                if H is None:
                    continue
                pairs = []
                for k, dk in enumerate(ids):
                    errs = [(np.abs(cv2.perspectiveTransform(self.corners_m[m].reshape(-1, 1, 2), H).reshape(4, 2)
                                    - norm[k]).max(), m) for m, tm in enumerate(self.tags) if tm["id"] == dk]
                    if errs:
                        e, m = min(errs)
                        if e < MATCH_TOL:
                            pairs.append((k, m))
                if len(pairs) > len(best):
                    best = pairs
        used = {k for k, _ in best}
        return best, [k for k in range(len(ids)) if k not in used]


def sheet_pose(sheet, pairs, rays, scale=1.0):
    """Camera <- page pose from matched tags. scale = printed size / PDF size."""
    obj = np.concatenate([np.c_[sheet.corners_m[m] * scale, np.zeros(4)] for _, m in pairs])
    ray = np.concatenate([rays[k] for k, _ in pairs])
    R, t = solve_pose(obj, ray)
    reproj = (obj @ R.T + t)
    err = np.linalg.norm(reproj[:, :2] / reproj[:, 2:] - ray[:, :2] / ray[:, 2:], axis=1)
    return R, t, obj, err


def depth_scale_ratio(pts_cam, depth, px, win=4):
    """measured depth / predicted depth at points on the paper (median over points)."""
    h, w = depth.shape
    r = []
    for (u, v), p in zip(px, pts_cam):
        u, v = int(round(u)), int(round(v))
        patch = depth[max(0, v - win):min(h, v + win + 1), max(0, u - win):min(w, u + win + 1)]
        patch = patch[patch > 0]
        if len(patch) >= 5 and p[2] > 0:
            r.append(np.median(patch) / p[2])
    return (float(np.median(r)), len(r)) if len(r) >= 4 else (None, len(r))


def tag_pose(rays4, size_m):
    """Camera <- tag pose of a single square tag (corners in OpenCV order), tag centre at origin."""
    s = size_m / 2
    obj = np.array([[-s, -s, 0], [s, -s, 0], [s, s, 0], [-s, s, 0]], float)
    return solve_pose(obj, rays4)


class TableCalibrator:
    """Accumulates sheet detections while things are still; gives a smoothed camera<-table pose."""

    def __init__(self, sheet=None, keep=30):
        self.sheet = sheet or TagSheet()
        self.keep = keep
        self.poses, self.scales = [], []
        self.scale = 1.0          # A4 print at 100%: PDF sizes are the real sizes
        self.depth_check = None
        self.T_cam_table = None
        self.info = {}
        if os.path.exists(CALIB):
            try:
                with open(CALIB) as f:
                    c = json.load(f)
                if c.get("method") == "tag_sheet":
                    self.T_cam_table = np.array(c["T_cam_table"])
            except Exception:
                pass

    def update(self, ids, corners_px, pixels_to_rays, depth=None):
        """Feed one frame's detections. Returns dict with matched/other detections and current pose."""
        out = {"pairs": [], "other": list(range(len(ids))) if ids is not None else []}
        if ids is None or len(ids) == 0:
            return out
        ids = np.asarray(ids).ravel()
        px = [c.reshape(4, 2) for c in corners_px]
        rays = np.stack([pixels_to_rays(p) for p in px])
        pairs, other = self.sheet.match(ids, rays)
        out.update(pairs=pairs, other=other, rays=rays)
        if len(pairs) < 3:
            return out
        R, t, obj, err = sheet_pose(self.sheet, pairs, rays, 1.0)
        if depth is not None:
            pts = obj @ R.T + t
            allpx = np.concatenate([px[k] for k, _ in pairs])
            ratio, n = depth_scale_ratio(pts, depth, allpx)
            if ratio is not None:
                self.scales = (self.scales + [ratio])[-200:]
                self.depth_check = float(np.median(self.scales))
        s = self.scale
        R, t, obj, err = sheet_pose(self.sheet, pairs, rays, s)
        self.poses = (self.poses + [(cv2.Rodrigues(R)[0].ravel(), t)])[-self.keep:]
        rv = np.median([p[0] for p in self.poses], axis=0)
        tv = np.median([p[1] for p in self.poses], axis=0)
        self.T_cam_table, _ = board_to_table(cv2.Rodrigues(rv)[0], tv)
        self.info = {"tags_used": len(pairs), "reproj_px": float(np.mean(err) * 650),
                     "depth_check": self.depth_check}
        out["T_cam_table"] = self.T_cam_table
        return out

    def save(self, intr, serial=None):
        T = self.T_cam_table
        res = {"method": "tag_sheet", "camera_serial": serial,
               "image_size": [intr.width, intr.height],
               "frame_note": "table frame: origin at tag sheet's page top-left corner, x right along the "
                             "page's top edge, y toward the top edge, z up. T_cam_table maps table points "
                             "into the camera frame (metres).",
               "T_cam_table": np.round(T, 6).tolist(),
               "T_table_cam": np.round(np.linalg.inv(T), 6).tolist(),
               "camera_height_m": round(float(np.linalg.inv(T)[2, 3]), 4), **{k: v for k, v in self.info.items()}}
        with open(CALIB, "w") as f:
            json.dump(res, f, indent=2)
        return res


def to_table(T_cam_table, p_cam):
    T = np.linalg.inv(T_cam_table)
    return T[:3, :3] @ np.asarray(p_cam) + T[:3, 3]
