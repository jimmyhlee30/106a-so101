"""Write the calibration board as a PDF to print at 100% ("Actual size", not "Fit to page").

    camera/.venv/bin/python camera/make_board.py      # -> camera/charuco_board.pdf
"""
import os

import cv2
import numpy as np
from PIL import Image

from board import MARKER_MM, SQUARE_MM, SQUARES_X, SQUARES_Y, make_board

PX_PER_MM = 12                     # 304.8 dpi; makes 35 mm squares exactly 420 px
PAGE_MM = (215.9, 279.4)           # US Letter


def main():
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "charuco_board.pdf")
    pw, ph = (round(m * PX_PER_MM) for m in PAGE_MM)
    page = np.full((ph, pw), 255, np.uint8)

    bw, bh = round(SQUARES_X * SQUARE_MM * PX_PER_MM), round(SQUARES_Y * SQUARE_MM * PX_PER_MM)
    img = make_board().generateImage((bw, bh), marginSize=0, borderBits=1)
    x0, y0 = (pw - bw) // 2, round(9 * PX_PER_MM)
    page[y0:y0 + bh, x0:x0 + bw] = img

    # 100 mm ruler under the board to check the print scale
    y = y0 + bh + round(5 * PX_PER_MM)
    x1 = x0 + round(100 * PX_PER_MM)
    cv2.line(page, (x0, y), (x1, y), 0, 4)
    for x in (x0, x1):
        cv2.line(page, (x, y - 25), (x, y + 25), 0, 4)
    txt = [f"This line must measure 100 mm. Squares must measure {SQUARE_MM:g} mm.",
           f"ChArUco {SQUARES_X}x{SQUARES_Y}, square {SQUARE_MM:g} mm, marker {MARKER_MM:g} mm, DICT_4X4_50.",
           "Print at 100% / Actual size. Keep it flat (tape it to cardboard)."]
    for i, t in enumerate(txt):
        cv2.putText(page, t, (x0, y + round((5 + 4.5 * i) * PX_PER_MM)), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 0, 2)

    Image.fromarray(page).save(out, resolution=PX_PER_MM * 25.4)
    print("wrote", out)


if __name__ == "__main__":
    main()
