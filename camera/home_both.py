"""Both arms (or one: --arm right/left) -> folded rest (home), then torque off. Gripper opens to 20% first so the
cloth drops. Uses the right arm's folded rest for both (same LeRobot joint convention).

    sim/.venv/bin/python -u camera/home_both.py [--arm both]
"""
import argparse, importlib.util, json, os, threading

HERE = os.path.dirname(os.path.abspath(__file__))
HOME = {"shoulder_pan": 1.3, "shoulder_lift": -100.9, "elbow_flex": 96.0, "wrist_flex": -96.9, "wrist_roll": -1.2}


def load(arm):
    os.environ["ARM"] = arm
    spec = importlib.util.spec_from_file_location(f"pinch_{arm}", os.path.join(HERE, "pinch_left.py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def home(arm, m):
    r = m.Remote()
    try:
        g = max(r(op="read")["q"]["gripper"], 20.0)
        r(op="move", q={"gripper": g}, speed=30)
        r(op="move", q={**HOME, "gripper": g}, speed=8)
        r.p.stdin.write(json.dumps({"op": "quit", "home": False}) + "\n"); r.p.stdin.flush()
        r.p.wait(timeout=20); print(f"{arm}: home, torque off", flush=True)
    except BaseException as ex:
        print(f"{arm}: {ex}", flush=True); r.quit()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--arm", default="both"); a = ap.parse_args()
    arms = ["right", "left"] if a.arm == "both" else [a.arm]
    ms = {arm: load(arm) for arm in arms}
    th = [threading.Thread(target=home, args=(arm, ms[arm])) for arm in arms]
    for t in th: t.start()
    for t in th: t.join()


if __name__ == "__main__":
    main()
