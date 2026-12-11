"""Sewing machine foot pedal (Diya's servo arm, three-joint-arm/README.md section 7, Dec 9 setup) on the Jetson's third
USB port. Press = shoulder_lift 88 deg, release = 75 deg (LeRobot degrees: (tick - mid) * 360/4095, mid = middle of the
calibrated range stored in the motor's Min/Max_Position_Limit). Base (shoulder_pan) is held where it is.

    ~/lerobot-env/bin/python foot_pedal.py [--angle 88] [--release 75] [--hold 3] [--stroke 1.0]
Presses smoothly, holds --hold seconds (machine sews), releases, torque off. Ctrl-C = release + torque off.
"""
import argparse, time
from lerobot.motors import Motor, MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus

PORT = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B79083205-if00"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--angle", type=float, default=88.0, help="press angle, deg (README: 88)")
    ap.add_argument("--release", type=float, default=75.0, help="release angle, deg (README: 75)")
    ap.add_argument("--hold", type=float, default=3.0, help="seconds to keep the pedal pressed")
    ap.add_argument("--stroke", type=float, default=1.0, help="seconds for the press / release motion")
    a = ap.parse_args()
    bus = FeetechMotorsBus(PORT, {"shoulder_pan": Motor(1, "sts3215", MotorNormMode.DEGREES),
                                  "shoulder_lift": Motor(2, "sts3215", MotorNormMode.DEGREES)})
    bus.connect(handshake=False)
    rd = lambda r, m: bus.read(r, m, normalize=False)
    lo, hi = rd("Min_Position_Limit", "shoulder_lift"), rd("Max_Position_Limit", "shoulder_lift")
    mid = (lo + hi) / 2
    tick = lambda deg: int(round(min(max(mid + deg * 4095 / 360, lo), hi)))
    deg = lambda t: (t - mid) * 360 / 4095

    def glide(t1, secs):
        t0 = rd("Present_Position", "shoulder_lift"); n = max(1, int(secs * 50))
        for k in range(1, n + 1):
            s = k / n; s = s * s * (3 - 2 * s)                              # eased
            bus.write("Goal_Position", "shoulder_lift", int(round(t0 + (t1 - t0) * s)), normalize=False)
            time.sleep(secs / n)
        time.sleep(0.3)
        return deg(rd("Present_Position", "shoulder_lift"))

    for m in ("shoulder_pan", "shoulder_lift"):                             # hold where it is, then torque on
        bus.write("Goal_Position", m, rd("Present_Position", m), normalize=False)
        bus.write("Torque_Enable", m, 1, normalize=False)
    try:
        print(f"pedal: at {deg(rd('Present_Position', 'shoulder_lift')):.1f} deg", flush=True)
        print(f"pedal: PRESS -> {a.angle} deg: reached {glide(tick(a.angle), a.stroke):.1f}", flush=True)
        time.sleep(a.hold)
    finally:
        print(f"pedal: RELEASE -> {a.release} deg: reached {glide(tick(a.release), a.stroke):.1f}", flush=True)
        for m in ("shoulder_pan", "shoulder_lift"):
            bus.write("Torque_Enable", m, 0, normalize=False)
        bus.disconnect(disable_torque=False)
        print("pedal: released, torque off", flush=True)


if __name__ == "__main__":
    main()
