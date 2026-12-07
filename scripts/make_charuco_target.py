#!/usr/bin/env python3
"""Generate a printable ChArUco target for MoveIt hand-eye calibration.

Output: charuco_5x7_sq35_mk26.png
Print at 100% / Actual Size on A4. Verify a square with a ruler afterwards.
"""
import cv2
import numpy as np

# --- target geometry (must match what you enter in MoveIt's Target tab) ----
SQUARES_X      = 5            # number of chessboard squares along X
SQUARES_Y      = 7            # number of chessboard squares along Y
SQUARE_LEN_M   = 0.035        # 35 mm
MARKER_LEN_M   = 0.026        # 26 mm  (must be < SQUARE_LEN_M)
DICT           = cv2.aruco.DICT_5X5_250

# Print resolution. 300 DPI is plenty for laser printers.
DPI = 300
M_TO_PX = DPI / 0.0254          # pixels per metre
img_w_px = int(round(SQUARES_X * SQUARE_LEN_M * M_TO_PX))
img_h_px = int(round(SQUARES_Y * SQUARE_LEN_M * M_TO_PX))

aruco_dict = cv2.aruco.getPredefinedDictionary(DICT)
board = cv2.aruco.CharucoBoard(
    (SQUARES_X, SQUARES_Y), SQUARE_LEN_M, MARKER_LEN_M, aruco_dict
)

img = board.generateImage((img_w_px, img_h_px), marginSize=20, borderBits=1)

out = "charuco_5x7_sq35_mk26.png"
cv2.imwrite(out, img)
print(f"Wrote {out}  ({img_w_px}x{img_h_px} px @ {DPI} DPI)")
print(f"Physical size: {SQUARES_X*SQUARE_LEN_M*100:.1f} cm x "
      f"{SQUARES_Y*SQUARE_LEN_M*100:.1f} cm")
print("MoveIt panel values:")
print(f"  markers, X        = {SQUARES_X}")
print(f"  markers, Y        = {SQUARES_Y}")
print(f"  marker size (m)   = {MARKER_LEN_M}")
print(f"  square size (m)   = {SQUARE_LEN_M}")
print(f"  dictionary        = DICT_5X5_250")
