"""Simplest pick: fixed positions, go down, close, attach cloth to the jaws, lift.

  .venv/bin/mjpython simple_pick.py      # 3D viewer, runs automatically
  .venv/bin/python simple_pick.py --headless

The cloth is attached to the gripper when the jaws close (not held by friction).
"""

import sys
import time

import mujoco
import numpy as np

from cell import CTRL_HZ, PLATFORM_TOP, SIDES, SewingCell

GRASP = {"left": np.array([-0.088, 0.06]), "right": np.array([0.088, 0.06])}  # xy, m
FABRIC_TOP = PLATFORM_TOP + 0.002
DOWN_Z = FABRIC_TOP + 0.0045   # grasp_center height that puts the closed tips on the cloth
UP_Z = FABRIC_TOP + 0.03
OPEN, CLOSED = 0.3, -0.15      # gripper angle (rad)


def build():
    spec = mujoco.MjSpec.from_file("scene.xml")
    for s in SIDES:  # one "attach" constraint per arm, off until the jaws close
        e = spec.add_equality()
        e.name, e.type, e.objtype = f"{s}_hold", mujoco.mjtEq.mjEQ_CONNECT, mujoco.mjtObj.mjOBJ_BODY
        e.name1, e.name2, e.active = f"{s}_gripper", "fabric_0", False
    return spec


class SimpleCell(SewingCell):
    def __init__(self):
        super().__init__()
        self.m = build().compile()
        self.d = mujoco.MjData(self.m)
        mujoco.mj_forward(self.m, self.d)


def plan(c, lift=0.06):
    def opening(s, p):
        r = p[:2] - c.arms[s].p_wb[:2]
        r /= np.linalg.norm(r)
        return np.array([-r[1], r[0], 0.0])

    def go(targets, grip, secs):
        start = {s: c.grasp_pose(s)[0] for s in targets}
        g0 = {s: c.d.ctrl[c.arms[s].grip_act] for s in grip}
        n = int(secs * CTRL_HZ)
        for i in range(1, n + 1):
            a = 0.5 - 0.5 * np.cos(np.pi * i / n)
            for s, p in targets.items():
                q = start[s] + a * (p - start[s])
                c.set_arm(s, c.ik(s, q, opening=opening(s, q), prefer_finger=[0, 0, -1]).q)
            for s, gq in grip.items():
                c.set_grip_q(s, g0[s] + a * (gq - g0[s]))
            c.step()
            yield

    def attach(s):
        """Pin the cloth vertex nearest the jaw tips to the gripper, where it is now."""
        m, d, a = c.m, c.d, c.arms[s]
        tip = c.grasp_pose(s)[0]
        v = d.xpos[c.vert_bodies]
        k = c.vert_bodies[np.argmin(np.linalg.norm(v[:, :2] - tip[:2], axis=1))]
        eq = m.equality(f"{s}_hold").id
        m.eq_obj2id[eq] = k
        R, p = d.xmat[a.gripper_body].reshape(3, 3), d.xpos[a.gripper_body]
        m.eq_data[eq, 0:3] = R.T @ (d.xpos[k] - p)      # the vertex's spot, in the gripper frame
        m.eq_data[eq, 3:6] = 0.0                        # ... joined to the vertex itself
        d.eq_active[eq] = 1

    pt = lambda s, z: np.array([*GRASP[s], z])  # noqa: E731
    for s in SIDES:  # start above the grasp points, jaws open
        r = c.ik(s, pt(s, UP_Z), opening=opening(s, pt(s, UP_Z)), prefer_finger=[0, 0, -1],
                 q_now=np.array([0.0, -0.6, 0.6, 1.0, 1.6]))
        c.place(s, r.q, OPEN)
    yield from go({}, {}, 0.5)
    for s in SIDES:  # one arm at a time
        yield from go({s: pt(s, DOWN_Z)}, {}, 1.0)
        yield from go({}, {s: CLOSED}, 0.6)
        attach(s)
        yield from go({s: pt(s, DOWN_Z + 0.01)}, {}, 0.6)
    yield from go({s: pt(s, DOWN_Z + lift) for s in SIDES}, {}, 2.0)  # both up (5 cm by default)
    yield from go({}, {}, 1.0)


def main():
    c = SimpleCell()
    if "--headless" in sys.argv:
        for _ in plan(c):
            pass
        v = c.fabric_xyz()
        for s in SIDES:
            near = np.linalg.norm(v[:, :2] - c.grasp_pose(s)[0][:2], axis=1) < 0.03
            print(f"{s}: jaws {1000 * (c.grasp_pose(s)[0][2] - PLATFORM_TOP):.0f} mm up, "
                  f"cloth there {1000 * (v[near, 2].max() - PLATFORM_TOP):.0f} mm up")
        return
    from mujoco import viewer
    with viewer.launch_passive(c.m, c.d) as v:
        v.cam.lookat[:] = [0.0, 0.0, 0.09]
        v.cam.distance, v.cam.azimuth, v.cam.elevation = 0.75, 65, -38
        seq = plan(c)
        while v.is_running():
            t = time.time()
            with v.lock():
                next(seq, None) or c.step()
            v.sync()
            time.sleep(max(0.0, 1 / CTRL_HZ - (time.time() - t)))


if __name__ == "__main__":
    main()
