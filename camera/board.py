"""The ChArUco calibration board, shared by make_board.py and calibrate.py.

5 x 7 squares of 35 mm with 26 mm ArUco markers (DICT_4X4_50): 175 x 245 mm, fits US Letter and A4.
If your print isn't exactly 35 mm per square, measure it and pass --square-mm to calibrate.py.
"""
import cv2

SQUARES_X, SQUARES_Y = 5, 7
SQUARE_MM, MARKER_MM = 35.0, 26.0
DICTIONARY = cv2.aruco.DICT_4X4_50


def make_board(square_mm=SQUARE_MM):
    marker_mm = square_mm * MARKER_MM / SQUARE_MM
    return cv2.aruco.CharucoBoard((SQUARES_X, SQUARES_Y), square_mm / 1000, marker_mm / 1000,
                                  cv2.aruco.getPredefinedDictionary(DICTIONARY))
