"""Hardware check: move each SO-101 motor a little and back, one at a time, and report PASS/FAIL.

This drives the real arm (it is not collected by pytest). Run from the repo root:

  python tests/motor_check.py                          # all six, asks before each; only the motor
                                                       # under test has torque, so HOLD the arm
  python tests/motor_check.py shoulder_lift elbow_flex # just these joints
  python tests/motor_check.py --auto                   # no holding: every other joint holds itself;
                                                       # shoulder_lift stays limp and is skipped
  python tests/motor_check.py --auto --include-lift    # same, but shoulder_lift holds and is tested too
  python tests/motor_check.py --auto --include-lift --arm camera      # pick an arm by name (arms.py)
  python tests/motor_check.py --auto --limp shoulder_lift elbow_flex --arm no_camera
                                                       # keep faulty motors unpowered
  python tests/motor_check.py --port /dev/tty.usbmodemXXXX

Each check moves the joint ~10 deg toward the middle of its range, then back. It does not use the
calibration file: it works in raw ticks and reads the range limits stored on each motor.

Safety:
  * torque limit lowered to 50% during the check (restored afterwards)
  * a watchdog cuts torque at once if the joint sags while just holding (> 5 deg), moves the WRONG
    way (> 3 deg), or runs away (> 15 deg from its goal)
  * joints too close to the end of their range are skipped
  * all torque off on exit (Ctrl-C included): the arm goes limp, so support it

Reading the result:
  PASS                       motor and joint are fine
  FAIL ... WRONG WAY / RUNAWAY   motor pushes away from its goal (e.g. a reversed motor), or the joint is
                             overpowered by gravity; compare the load sign with a passing motor
  FAIL ... drifted           could not even hold still
  SKIP                       move that joint to mid-range by hand and run it again
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from lerobot.motors import Motor, MotorNormMode  # noqa: E402

from arms import ARMS, arm_for_port, port_for_arm  # noqa: E402

try:  # LeRobot >= 0.7
    from lerobot.motors import SerialMotorsBus as MotorsBus  # noqa: E402
except ImportError:  # older LeRobot (e.g. 0.5.x on the Jetson)
    from lerobot.motors.feetech import FeetechMotorsBus as MotorsBus  # noqa: E402

NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
TICKS_PER_DEG = 4096 / 360
DELTA_DEG = 10
TEST_TORQUE_LIMIT = 500  # of 1000; RAM register, restored afterwards
WRONG_WAY_DEG = 3
RUNAWAY_DEG = 15
HOLD_DRIFT_DEG = 5


class MotorChecker:
    def __init__(self, bus, auto=False, include_lift=False, limp=()):
        self.bus, self.auto, self.include_lift = bus, auto, include_lift
        self.limp = set(limp)  # never powered at all (e.g. motors known to be faulty)

    def rd(self, reg, j):
        return self.bus.read(reg, j, normalize=False, num_retry=2)

    def wr(self, reg, j, v):
        self.bus.write(reg, j, int(v), normalize=False, num_retry=2)

    def off(self, j):
        self.wr("Torque_Enable", j, 0)

    def keeps_holding(self, j):
        return self.auto and j not in self.limp and (j != "shoulder_lift" or self.include_lift)

    def hold_all(self):
        """--auto: every joint that will hold itself gets torque at its current position, at reduced force."""
        for n in NAMES:
            if self.keeps_holding(n):
                self.wr("Goal_Position", n, self.rd("Present_Position", n))
                self.wr("Torque_Limit", n, min(self.rd("Torque_Limit", n), TEST_TORQUE_LIMIT))
                self.wr("Torque_Enable", n, 1)

    def glide(self, j, a, b, sign, steps=30):
        """Move the goal a -> b (ticks). Returns (ok, reason). The watchdog checks every step."""
        start = self.rd("Present_Position", j)
        for i in range(1, steps + 1):
            goal = a + (b - a) * i / steps
            self.wr("Goal_Position", j, goal)
            time.sleep(0.04)
            p = self.rd("Present_Position", j)
            if sign * (p - start) < -WRONG_WAY_DEG * TICKS_PER_DEG:
                self.off(j)
                return False, (f"WRONG WAY: asked {'+' if sign > 0 else '-'}, "
                               f"moved {(p - start) / TICKS_PER_DEG:+.1f} deg")
            if abs(p - goal) > RUNAWAY_DEG * TICKS_PER_DEG and i > 5:
                self.off(j)
                return False, f"RUNAWAY: {abs(p - goal) / TICKS_PER_DEG:.1f} deg from goal"
        time.sleep(0.4)
        return True, ""

    def check_joint(self, j):
        lo, hi = self.rd("Min_Position_Limit", j), self.rd("Max_Position_Limit", j)
        p0 = self.rd("Present_Position", j)
        sign = 1 if p0 < (lo + hi) / 2 else -1  # always toward the middle of the range
        d = sign * DELTA_DEG * TICKS_PER_DEG
        if not lo + 20 <= p0 + d <= hi - 20:
            return f"SKIP {j}: at {p0} ticks, too close to its limit ({lo}..{hi}). Move it to mid-range by hand."
        tl = self.rd("Torque_Limit", j)
        try:
            self.wr("Goal_Position", j, p0)  # no jump when torque comes on
            self.wr("Torque_Limit", j, min(tl, TEST_TORQUE_LIMIT))
            self.wr("Torque_Enable", j, 1)
            time.sleep(0.3)
            held = self.rd("Present_Position", j)
            if abs(held - p0) > HOLD_DRIFT_DEG * TICKS_PER_DEG:
                self.off(j)
                return f"FAIL {j}: drifted {(held - p0) / TICKS_PER_DEG:+.1f} deg just holding still (torque cut)"
            ok, why = self.glide(j, p0, p0 + d, sign)
            if not ok:
                return f"FAIL {j}: {why} (torque cut)"
            out = self.rd("Present_Position", j)
            load = self.rd("Present_Load", j)
            ok, why = self.glide(j, p0 + d, p0, -sign)
            back = self.rd("Present_Position", j)
            if not ok:
                return f"FAIL {j}: on the way back, {why} (torque cut)"
            moved = (out - p0) / TICKS_PER_DEG
            good = abs(moved - sign * DELTA_DEG) < DELTA_DEG / 2
            return (f"{'PASS' if good else 'FAIL'} {j}: asked {sign * DELTA_DEG:+d} deg, moved {moved:+.1f}, "
                    f"back within {(back - p0) / TICKS_PER_DEG:+.1f}, load {load}")
        finally:
            if not self.keeps_holding(j):
                self.off(j)
            # in --auto mode a joint that passed keeps holding (the watchdog already cut torque on a failure)
            self.wr("Torque_Limit", j, min(tl, TEST_TORQUE_LIMIT) if self.keeps_holding(j) else tl)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("joints", nargs="*", help=f"joints to check (default: all): {' '.join(NAMES)}")
    ap.add_argument("--auto", action="store_true", help="no prompts; the other joints hold themselves")
    ap.add_argument("--include-lift", action="store_true", help="with --auto: also hold and check shoulder_lift")
    ap.add_argument("--limp", nargs="+", default=[], metavar="JOINT",
                    help="joints never powered or checked (e.g. faulty motors): shoulder_lift elbow_flex")
    ap.add_argument("--arm", choices=list(ARMS), default=None, help="which arm, by name (see arms.py)")
    ap.add_argument("--port", default=None, help="serial port (default: --arm, else auto-detect)")
    a = ap.parse_args()
    bad = [j for j in a.joints + a.limp if j not in NAMES]
    if bad:
        ap.error(f"unknown joint(s) {bad}; choose from {NAMES}")
    skip_lift = a.auto and not a.include_lift  # --auto keeps shoulder_lift limp unless asked
    joints = a.joints or [n for n in NAMES if not (skip_lift and n == "shoulder_lift")]
    joints = [j for j in joints if j not in a.limp]

    if a.port is None and a.arm:
        a.port = port_for_arm(a.arm)
        if not a.port:
            ap.error(f"arm '{a.arm}' isn't plugged in (USB serial {ARMS[a.arm]} not found)")
    if a.port is None:
        from arm import find_port  # arm.py needs LeRobot >= 0.7; pass --port on older installs
        a.port = find_port()
    bus = MotorsBus(port=a.port,
                          motors={n: Motor(i + 1, "sts3215", MotorNormMode.DEGREES) for i, n in enumerate(NAMES)})
    bus.connect(handshake=False)
    mc = MotorChecker(bus, auto=a.auto, include_lift=a.include_lift, limp=a.limp)
    results = []
    try:
        for n in NAMES:
            mc.off(n)
        print(f"Arm: {arm_for_port(a.port) or 'not in arms.py'} on {a.port}")
        print("All motors limp. Supply:", mc.rd("Present_Voltage", "shoulder_pan") / 10, "V")
        if a.auto:
            mc.hold_all()
            limp = [n for n in NAMES if not mc.keeps_holding(n)]
            print("AUTO: all joints holding." if not limp
                  else f"AUTO: all joints holding except {', '.join(limp)} (limp, not powered).")
        for j in joints:
            if a.auto:
                print(f"\n{j}: testing in 2 s (Ctrl-C to stop)...", flush=True)
                time.sleep(2)
            else:
                ans = input(f"\n{j}: hold the arm with this joint mid-range. ENTER to test, s to skip... ")
                if ans.strip().lower() == "s":
                    results.append(f"SKIP {j}")
                    continue
            r = mc.check_joint(j)
            print(" ", r, flush=True)
            results.append(r)
        print("\nSUMMARY")
        for r in results:
            print(" ", r)
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        bus.disconnect(disable_torque=True)
        print("done (all torque off: the arm is limp)")


if __name__ == "__main__":
    main()
