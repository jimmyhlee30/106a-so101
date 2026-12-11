"""Hold the left arm and take JSON-line commands on stdin (used by pinch_left.py over ssh).

  {"op": "read"}                         -> {"q": {...}}
  {"op": "move", "q": {...}, "speed": 15} -> {"q": {...}}
  {"op": "path", "qs": [{...}, ...], "speed": 15, "duration": s} -> one smooth motion through all, {"q": {...}}
  Gripper target <= 5 = grip: after closing, the gripper is squeezed SQUEEZE ticks past where it stopped
  (same force on both arms whatever their calibration) and left alone until it is opened again.
  {"op": "frame"}                        -> saves /tmp/srv.png + /tmp/srv_d.npy (float32), {"ok": true}
  {"op": "quit", "home": true}           -> back to start pose, torque off
Any error or end of input: back to the start pose, torque off.
"""
import json, os, shutil, sys, time
import numpy as np
from arm_io import Arm

LATEST = "/tmp/sewing_latest_"
arm = Arm()
for _try in range(3):                     # the bus can drop a packet right after torque comes on
    try:
        home = arm.read(); break
    except Exception as e:
        if _try == 2:
            try:
                arm.robot.bus.disable_torque()      # never leave the arm stiff after a failed start
            except Exception:
                pass
            raise
        time.sleep(0.5)
# stronger grip than LeRobot's default (Max_Torque_Limit 500, Protection_Current 250, Overload_Torque 25);
# written while torque is briefly off, before anything moves (the arm is resting)
GRIP = {"Max_Torque_Limit": 1000, "Torque_Limit": 1000, "Protection_Current": 400, "Overload_Torque": 80}
# Torque_Limit is the live limit (RAM); Max_Torque_Limit only seeds it at power-up
bus = arm.robot.bus
SQUEEZE = int(os.environ.get("SQUEEZE", {"left": 85}.get(os.environ.get("ARM", "left"), 60)))   # user 2026-12-10: left 85 (close a little more)   # was 550: user 2026-12-09 set 60 (too strong)   # ticks past contact = grip force; left gentler (it was pulling the cloth)
MIN0 = bus.read("Min_Position_Limit", "gripper", normalize=False)       # restored on exit
MINLIM = max(0, MIN0 - 700)
with bus.torque_disabled():
    for reg, val in GRIP.items():
        bus.write(reg, "gripper", val)
    bus.write("Min_Position_Limit", "gripper", MINLIM, normalize=False)
    bus.sync_write("Goal_Position", bus.sync_read("Present_Position"))   # no jump when torque returns
GRIP_READ = {r: bus.read(r, "gripper", normalize=False) for r in GRIP}
def say(o): print(json.dumps(o), flush=True)
say({"grip_regs": GRIP_READ})
say({"ready": True, "q": home})
squeeze = False
go_home = True
def grip_mode(qs):
    """Before a motion: returns joints to skip; after closing, squeeze."""
    global squeeze
    g = qs[-1].get("gripper")
    if g is not None and g > 5:
        squeeze = False
    return ("gripper",) if squeeze else ()
def after(qs):
    global squeeze
    g = qs[-1].get("gripper")
    if g is not None and g <= 5 and not squeeze:
        p = bus.read("Present_Position", "gripper", normalize=False, num_retry=5)
        bus.write("Goal_Position", "gripper", max(MINLIM, p - SQUEEZE), normalize=False); squeeze = True
try:
    for line in sys.stdin:
        c = json.loads(line)
        if c["op"] == "read":
            say({"q": arm.read()})
        elif c["op"] == "move":
            sk = grip_mode([c["q"]]); q = arm.move_to(c["q"], c.get("speed", 15), skip=sk); after([c["q"]]); say({"q": q})
        elif c["op"] == "path":
            sk = grip_mode(c["qs"]); q = arm.path(c["qs"], c.get("speed", 15), c.get("duration"), skip=sk); after(c["qs"]); say({"q": q})
        elif c["op"] == "frame":
            t = time.time()
            while os.path.getmtime(LATEST + "color.png") < t + 0.3:
                if time.time() - t > 5:
                    raise RuntimeError("camera viewer not writing frames")
                time.sleep(0.05)
            shutil.copy(LATEST + "color.png", "/tmp/srv.png")
            np.save("/tmp/srv_d.npy", np.load(LATEST + "depth.npy").astype(np.float32))
            say({"ok": True})
        elif c["op"] == "quit":
            go_home = c.get("home", True)        # home: false = torque off right here (caller already parked the arm)
            break
finally:
    if go_home:
        arm.move_to(home, 8)                     # user 2026-12-10: going home was too fast
    try:
        with bus.torque_disabled():
            bus.write("Min_Position_Limit", "gripper", MIN0, normalize=False)
    except Exception as e:
        say({"warn": f"could not restore gripper min limit: {e}"})
    arm.close()
    say({"done": True, "torque": "off"})
