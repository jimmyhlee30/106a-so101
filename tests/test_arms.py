"""Hardware-free checks of arms.py: finding each named arm's port by its USB serial.

  python -m pytest tests/        or        python tests/test_arms.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import arms  # noqa: E402

CAM, NOCAM = arms.ARMS["camera"], arms.ARMS["no_camera"]


def fake_glob(paths):
    import fnmatch
    return lambda pat: [p for p in paths if fnmatch.fnmatch(p, pat)]


def with_ports(paths, fn):
    real = arms.glob.glob
    arms.glob.glob = fake_glob(paths)
    try:
        return fn()
    finally:
        arms.glob.glob = real


def test_mac_ports():
    ports = [f"/dev/tty.usbmodem{CAM}1", f"/dev/tty.usbmodem{NOCAM}1"]
    assert with_ports(ports, lambda: arms.port_for_arm("camera")) == ports[0]
    assert with_ports(ports, lambda: arms.port_for_arm("no_camera")) == ports[1]
    assert arms.arm_for_port(ports[1]) == "no_camera"


def test_linux_by_id_ports():
    links = [f"/dev/serial/by-id/usb-1a86_USB_Single_Serial_{CAM}-if00",
             f"/dev/serial/by-id/usb-1a86_USB_Single_Serial_{NOCAM}-if00"]
    assert with_ports(links, lambda: arms.port_for_arm("camera")) == links[0]
    assert arms.arm_for_port(links[1]) == "no_camera"


def test_unplugged_arm_is_none():
    assert with_ports([f"/dev/tty.usbmodem{CAM}1"], lambda: arms.port_for_arm("no_camera")) is None


def test_unknown_port():
    assert with_ports([], lambda: arms.arm_for_port("/dev/ttyUSB7")) is None


def test_names_and_serials_unique():
    assert set(arms.ARMS) == {"camera", "no_camera"}
    assert len(set(arms.ARMS.values())) == len(arms.ARMS)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
