"""Open the sewing cell in MuJoCo's 3D viewer and move the arms yourself (no script runs).

  .venv/bin/python view.py

Mouse: left-drag rotate, right-drag pan, scroll zoom. Right panel -> "Control": one slider per
motor (left_* / right_*, radians). ] / [ cycle cameras (incl. left_wrist_cam, right_wrist_cam),
Esc = free camera. Space pauses, Backspace resets.
"""

import numpy as np
from mujoco import viewer

from cell import SIDES, SewingCell


def main():
    cell = SewingCell()
    for s in SIDES:  # ready pose: jaws open, hovering above the fabric's side edges
        p = np.array([-0.088 if s == "left" else 0.088, 0.06, 0.105])
        r = cell.ik(s, p, opening=[0.0, 1.0, 0.0] if s == "left" else [0.0, -1.0, 0.0],
                    prefer_finger=[0, 0, -1], q_now=np.array([0.0, -0.6, 0.6, 1.0, 1.6]))
        cell.place(s, r.q, 0.3)
    viewer.launch(cell.m, cell.d)


if __name__ == "__main__":
    main()
