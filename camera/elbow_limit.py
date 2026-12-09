"""Read, or raise, the stored position limits of one arm's elbow motor. Runs on the Jetson, in ~/jimmy-so101.

    python elbow_limit.py left            read only: prints the elbow's limits and where it is now
    python elbow_limit.py left --max 3242 writes Max_Position_Limit (raw ticks), after saving the old limits
                                          to elbow_limit_backup_<arm>.json next to this file
    python elbow_limit.py left --restore  puts back what that backup file holds

The motor enforces these limits itself, so the server cannot command past them. Torque is switched off for
the write (the limits live in the motor's EEPROM) and stays off: nothing moves.
"""
import argparse
import json
import os
import sys

PORTS = {"left": ("/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B79082903-if00", "so101_follower_1"),
         "right": ("/dev/serial/by-id/usb-1a86_USB_Single_Serial_5AE6058506-if00", "so101_right")}
HERE = os.path.dirname(os.path.abspath(__file__))
JOINT = "elbow_flex"
SANE = (2048, 3400)        # a new maximum outside this is refused: the saved file's range ends at 3371


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("arm", choices=PORTS)
    ap.add_argument("--max", type=int, help="new Max_Position_Limit, raw ticks")
    ap.add_argument("--restore", action="store_true")
    a = ap.parse_args()
    port, ident = PORTS[a.arm]
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

    robot = SO101Follower(SO101FollowerConfig(port=port, id=ident, disable_torque_on_disconnect=False))
    bus = robot.bus
    bus.connect()
    try:
        def limits():
            return {k: int(bus.read(k, JOINT, normalize=False)) for k in ("Min_Position_Limit", "Max_Position_Limit")}

        now = limits()
        pos = int(bus.read("Present_Position", JOINT, normalize=False))
        print(f"{a.arm} {JOINT}: limits {now}, position now {pos}")
        backup = os.path.join(HERE, f"elbow_limit_backup_{a.arm}.json")
        if a.restore:
            old = json.load(open(backup))
            new_max = old["Max_Position_Limit"]
        elif a.max is not None:
            new_max = a.max
            if not SANE[0] <= new_max <= SANE[1]:
                sys.exit(f"refused: {new_max} is outside {SANE}")
            if new_max <= now["Max_Position_Limit"]:
                sys.exit("refused: that is not higher than the current maximum")
            if not os.path.exists(backup):                 # keep the very first values, whatever happens later
                json.dump(now, open(backup, "w"))
                print("saved", backup, now)
        else:
            return
        bus.disable_torque([JOINT])
        bus.write("Max_Position_Limit", JOINT, new_max, normalize=False)
        after = limits()
        print("now", after)
        if after["Max_Position_Limit"] != new_max:
            sys.exit("the motor did not keep the new value")
    finally:
        bus.disconnect(False)


if __name__ == "__main__":
    main()
