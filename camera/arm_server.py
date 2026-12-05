"""Hold the left arm and take JSON-line commands on stdin (used by pinch_left.py over ssh).

  {"op": "read"}                         -> {"q": {...}}
  {"op": "move", "q": {...}, "speed": 15} -> {"q": {...}}
  {"op": "frame"}                        -> saves /tmp/srv.png + /tmp/srv_d.npy (float32), {"ok": true}
  {"op": "quit", "home": true}           -> back to start pose, torque off
Any error or end of input: back to the start pose, torque off.
"""
import json, os, shutil, sys, time
import numpy as np
from arm_io import Arm

LATEST = "/tmp/sewing_latest_"
arm = Arm(); home = arm.read()
def say(o): print(json.dumps(o), flush=True)
say({"ready": True, "q": home})
try:
    for line in sys.stdin:
        c = json.loads(line)
        if c["op"] == "read":
            say({"q": arm.read()})
        elif c["op"] == "move":
            say({"q": arm.move_to(c["q"], c.get("speed", 15))})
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
            break
finally:
    arm.move_to(home, 15); arm.close()
    say({"done": True, "torque": "off"})
