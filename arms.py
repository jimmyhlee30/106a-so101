"""Named SO-101 arms, told apart by the USB serial number of their motor-controller board.

  camera     fully working arm, wrist camera mounted
  no_camera  shoulder_lift and elbow_flex motors (2 and 3) drive backwards: replace before use

The name is also the arm's calibration id, so each arm keeps its own calibration file
(~/.cache/huggingface/lerobot/calibration/robots/so_follower/<name>.json).
No LeRobot import here, so this works with any LeRobot version (e.g. the Jetson's 0.5.x).
"""

from __future__ import annotations

import glob
import os

ARMS = {
    "camera": "5B79082903",
    "no_camera": "5AE6058506",
}

# How the board shows up: Linux keeps a stable by-id link, macOS puts the serial in the device name.
_PORT_PATTERNS = ("/dev/serial/by-id/*{serial}*", "/dev/tty.usbmodem{serial}*")


def port_for_arm(name: str) -> str | None:
    """Serial port of the named arm, or None if it isn't plugged in."""
    serial = ARMS[name]
    for pat in _PORT_PATTERNS:
        found = sorted(glob.glob(pat.format(serial=serial)))
        if found:
            return found[0]
    return None


def arm_for_port(port: str) -> str | None:
    """Which named arm is on this port (None if unknown). Works for /dev/ttyACM0-style names too."""
    real = os.path.realpath(port)
    for name, serial in ARMS.items():
        if serial in port:
            return name
        for link in glob.glob(f"/dev/serial/by-id/*{serial}*"):
            if os.path.realpath(link) == real:
                return name
    return None
