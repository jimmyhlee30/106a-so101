"""No-hardware check: the gripper is never commanded past arm_io.GRIP_MAX_DEG (90 deg from closed).
Runs arm_io.Arm with each arm's real calibration file but a FAKE motor bus that records every command.
Nothing is sent to the motors.

    ~/lerobot-env/bin/python test_gripper_cap.py        (Jetson, next to arm_io.py)
"""
import importlib, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
bad = 0
for arm in ("left", "right"):
    os.environ["ARM"] = arm
    import arm_io
    arm_io = importlib.reload(arm_io)
    arm_io.SO101Follower.connect = lambda self, calibrate=False: None     # never open the port
    arm_io.time.sleep = lambda s: None
    a = arm_io.Arm(torque=True)
    g = a.robot.calibration["gripper"]; deg_per_pct = (g.range_max - g.range_min) * 360 / 4096 / 100
    cap = a.lim["gripper"][1]
    sent = []

    class FakeBus:
        pos = {j: 0.0 for j in arm_io.JOINTS}
        def sync_read(self, reg, num_retry=0): return dict(self.pos)
        def connect(self): pass

    bus = FakeBus(); a.robot.bus = bus

    def send_action(act, bus=bus):
        for k, v in act.items():
            bus.pos[k.removesuffix(".pos")] = v
        if "gripper.pos" in act:
            sent.append(act["gripper.pos"])
        return act
    a.robot.send_action = send_action

    # every gripper target the pinch / calibration code uses, plus ones that must be cut down
    cases = [("start 44.8 -> open 70 (pinch GRIP_OPEN)", 44.8, [70]), ("close 2", 70, [2]), ("re-open 70", 2, [70]),
             ("path 70,70,70", 2, [70, 70, 70]), ("ask 90", 44.8, [90]), ("ask 100", 44.8, [100]), ("ask 150", 44.8, [150]),
             ("no gripper key (home)", 44.8, [None])]
    print(f"== {arm}: full range {100 * deg_per_pct:.0f} deg; cap {cap:.1f} % = {cap * deg_per_pct:.1f} deg")
    for name, start, tg in cases:
        bus.pos.update({j: 0.0 for j in arm_io.JOINTS}); bus.pos["gripper"] = start; sent.clear()
        a.path([({} if t is None else {"gripper": t}) for t in tg], speed=30)
        mx = max(sent) if sent else start
        ok = mx <= cap + 1e-6
        bad += not ok
        print(f"  {'OK  ' if ok else 'FAIL'} {name:40s} max sent {mx:6.1f} % = {mx * deg_per_pct:5.1f} deg")
print("ALL OK: gripper never commanded past 90 deg" if not bad else f"{bad} FAILED")
sys.exit(1 if bad else 0)
