"""Read the exact tag layout of tag_sheet.pdf (page 1) into tag_sheet_layout.json.

    .venv/bin/python make_tag_layout.py

Each entry: id, size class (big/small), corners in mm on the page (x right, y down from the
page's top-left corner), in OpenCV corner order (as the detector returns them).
"""
import json
import os

import cv2
import numpy as np
import pymupdf

HERE = os.path.dirname(os.path.abspath(__file__))
DPI = 600


def main():
    page = pymupdf.open(os.path.join(HERE, "tag_sheet.pdf"))[0]
    pix = page.get_pixmap(dpi=DPI, colorspace=pymupdf.csGRAY)
    img = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width)
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_25h9))
    corners, ids, _ = det.detectMarkers(img)
    tags = []
    for c, i in zip(corners, ids.ravel()):
        mm = c.reshape(4, 2) / DPI * 25.4
        side = float(np.mean(np.linalg.norm(mm - np.roll(mm, 1, 0), axis=1)))
        tags.append({"id": int(i), "size_mm": round(side, 2), "corners_mm": np.round(mm, 3).tolist()})
    big = max(t["size_mm"] for t in tags)
    for t in tags:
        t["kind"] = "big" if t["size_mm"] > 0.75 * big else "small"
    tags.sort(key=lambda t: (t["kind"], t["id"]))
    out = {"source": "tag_sheet.pdf page 1", "family": "tag25h9",
           "page_mm": [page.rect.width / 72 * 25.4, page.rect.height / 72 * 25.4], "tags": tags}
    with open(os.path.join(HERE, "tag_sheet_layout.json"), "w") as f:
        json.dump(out, f, indent=1)
    for t in tags:
        print(t["kind"], t["id"], t["size_mm"], "mm, centre", np.round(np.mean(t["corners_mm"], 0), 1))


if __name__ == "__main__":
    main()
