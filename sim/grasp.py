"""Pinch-grasp fabric lying on a stiff, flat surface near its side edges, then lift 5 cm together.

  .venv/bin/python grasp.py                 # headless run + report
  .venv/bin/python grasp.py --stiffness 5e6 # stiffer fabric (bending Young's modulus, Pa); default limp
  .venv/bin/mjpython view.py                # 3D viewer: press G to run it

Per arm (left first, then right):
  1. hover above a point 2 cm inside the fabric's side edge, jaws open
  2. set both fingertips down on the fabric (known surface height + known jaw geometry)
  3. close to a jaw gap of GAP_FACTOR x fabric thickness: the moving jaw drags the cloth toward the
     fixed jaw and it bunches into a fold (two layers) between the tips
  4. test lift 1 cm. If the cloth didn't come up: open, set down again, retry with a smaller gap
     (x GAP_SHRINK each time) until the jaws touch
Then both arms lift 5 cm together.

Gripper orientation: the jaws open horizontally, across the arm's own vertical plane (a 5-joint arm
can only tilt its fingers within that plane, so this keeps both tips at the same height whatever
the tilt). Fingers lean toward straight down but tilt as much as reach needs.

Known: surface height, fabric thickness, fabric position (for now; perception later).
Not used anywhere: fabric stiffness. IK: placo (ik.py), solved every 1/50 s control tick.
"""

from __future__ import annotations

import argparse
import math
import time

import mujoco
import numpy as np

from cell import CTRL_HZ, PLATFORM_TOP, SIDES, SewingCell

# ---- task parameters (m) -----------------------------------------------------------------------
FABRIC_EDGE_X = 0.108   # fabric side edges at x = -/+ this (from the scene; perception later)
EDGE_INSET = 0.02       # grasp this far inside the edge: jaws never reach the bare platform
GRASP_Y = 0.06          # where along the edge (the arms can grasp AND lift 6+ cm only for y ~ 0.05-0.10)
OPEN_GAP = 0.022        # jaw gap while setting down
PRESS = 0.0005          # set the tips this far below the fabric top so they stay in contact
GAP_FACTOR = 2.1        # first try: gap = 2.1 x thickness (a fold = 2 layers)
GAP_SHRINK = 0.8        # each retry: gap *= this
TEST_LIFT = 0.01
FINAL_LIFT = 0.05
HOVER = 0.03
SPEED = 0.03            # m/s fingertip speed cap

DOWN = np.array([0.0, 0.0, -1.0])


def ease(s):
    return 0.5 - 0.5 * math.cos(math.pi * min(max(s, 0.0), 1.0))


class Grasper:
    def __init__(self, cell: SewingCell, log=print):
        self.c, self.log = cell, log
        self.goal = {}           # current Cartesian goal of each arm's grasp_center
        self.report = {}
        self._warned = set()

    # ------------------------------------------------------------------ geometry
    def opening(self, side, p):
        """Horizontal direction across the arm's vertical plane at point p."""
        rad = p[:2] - self.c.arms[side].p_wb[:2]
        rad /= np.linalg.norm(rad)
        return np.array([-rad[1], rad[0], 0.0])

    def solve(self, side, p, q_now=None):
        return self.c.ik(side, p, opening=self.opening(side, p), prefer_finger=DOWN, q_now=q_now)

    def grasp_xy(self, side):
        sx = -1 if side == "left" else 1
        return np.array([sx * (FABRIC_EDGE_X - EDGE_INSET), GRASP_Y, 0.0])

    def tip_drop(self, side, p, grip_q):
        """Distance from grasp_center down to the lowest point of the jaws at the pose IK gives for
        p (known robot geometry: the jaw collision shapes)."""
        c = self.c
        m, d = c.m, mujoco.MjData(c.m)
        a = c.arms[side]
        r = self.solve(side, p)
        d.qpos[:] = c.d.qpos
        d.qpos[a.qadr] = r.q
        d.qpos[a.grip_qadr] = grip_q
        mujoco.mj_kinematics(m, d)
        low = np.inf
        for g in range(m.ngeom):
            if m.geom_group[g] == 5 and m.geom_bodyid[g] in (a.gripper_body, a.jaw_body):
                mid = m.geom_dataid[g]
                v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
                low = min(low, float((d.geom_xpos[g][2] + v @ d.geom_xmat[g].reshape(3, 3)[2]).min()))
        return d.site_xpos[a.site][2] - low

    def touch_point(self, side, grip_q):
        """grasp_center target with the lowest jaw point PRESS below the fabric's top surface."""
        p = self.grasp_xy(side)
        surface = PLATFORM_TOP + self.c.fabric_thickness
        p[2] = surface + 0.02
        for _ in range(3):  # the tilt (and so the drop) depends a little on the height: iterate
            p[2] = surface - PRESS + self.tip_drop(side, p, grip_q)
        return p

    # ------------------------------------------------------------------ motion (one yield per control tick)
    def move(self, targets: dict, speed=SPEED, min_t=0.4):
        c = self.c
        start = {s: self.goal[s].copy() for s in targets}
        dist = max(np.linalg.norm(targets[s] - start[s]) for s in targets)
        n = max(int(max(dist / speed, min_t) * CTRL_HZ), 1)
        for i in range(1, n + 1):
            a = ease(i / n)
            for s, tgt in targets.items():
                p = start[s] + a * (tgt - start[s])
                r = self.solve(s, p)
                if not r.ok and (s, tuple(np.round(tgt, 3))) not in self._warned:
                    self._warned.add((s, tuple(np.round(tgt, 3))))
                    self.log(f"   ! {s}: can't reach {np.round(p, 3)} exactly (off by {1000 * r.pos_err:.1f} mm)")
                c.set_arm(s, r.q)
                self.goal[s] = p
            c.step()
            yield

    def grip(self, side, gap, t=0.6, lower_to=None):
        """Open/close to `gap`. With lower_to: move the arm there at the same time, so the jaw tips
        stay on the surface while they close (the tips' height changes ~1 cm between open and closed)."""
        c = self.c
        q0 = c.d.ctrl[c.arms[side].grip_act]
        q1 = c.gap_to_q(gap)
        p0 = self.goal[side].copy()
        n = int(t * CTRL_HZ)
        for i in range(1, n + 1):
            a = ease(i / n)
            c.set_grip_q(side, q0 + a * (q1 - q0))
            if lower_to is not None:
                self.goal[side] = p0 + a * (lower_to - p0)
                c.set_arm(side, self.solve(side, self.goal[side]).q)
            c.step()
            yield
        for _ in range(int(0.3 * CTRL_HZ)):  # let the cloth settle in the jaws
            c.step()
            yield

    def cloth_at_jaws(self, side):
        """Height (m above the platform) of the highest fabric point within 2.5 cm (xy) of the
        jaws. (On the real robot: check with the wrist camera instead.)"""
        p = self.c.grasp_pose(side)[0]
        v = self.c.fabric_xyz()
        near = np.linalg.norm(v[:, :2] - p[:2], axis=1) < 0.025
        return float(v[near, 2].max() - PLATFORM_TOP) if near.any() else 0.0

    # ------------------------------------------------------------------ the task
    def pick(self, side):
        c, t = self.c, self.c.fabric_thickness
        gap = GAP_FACTOR * t
        q_open = c.gap_to_q(OPEN_GAP)
        touch = self.touch_point(side, q_open)   # tips on the fabric with jaws open
        attempt = 0
        while True:
            attempt += 1
            self.log(f"{side}: attempt {attempt}: close to {1000 * gap:.1f} mm gap ({gap / t:.2f} x thickness)")
            yield from self.grip(side, OPEN_GAP, t=0.4)
            yield from self.move({side: touch + [0, 0, HOVER]})
            yield from self.move({side: touch}, speed=0.015)
            closed = self.touch_point(side, c.gap_to_q(gap))  # tips on the fabric with jaws closed
            yield from self.grip(side, gap, t=1.0, lower_to=closed)
            yield from self.move({side: closed + [0, 0, TEST_LIFT]}, speed=0.015)
            h = self.cloth_at_jaws(side)
            ok = h > TEST_LIFT * 0.6
            self.log(f"   test lift {1000 * TEST_LIFT:.0f} mm: cloth at the jaws rose to {1000 * h:.1f} mm -> {'HELD' if ok else 'slipped'}")
            if ok:
                self.report[side] = {"attempts": attempt, "gap_mm": round(1000 * gap, 2),
                                     "gap_x_thickness": round(gap / t, 2)}
                return
            if gap < 0.2 * t:
                self.log(f"   {side}: jaws fully closed and still no grip; giving up")
                self.report[side] = {"attempts": attempt, "gap_mm": None, "gap_x_thickness": None}
                return
            gap *= GAP_SHRINK
            yield from self.grip(side, OPEN_GAP, t=0.4)
            yield from self.move({side: touch + [0, 0, HOVER]})

    def run(self):
        """The whole sequence as a generator, one yield per 1/50 s control tick."""
        c = self.c
        q_open = c.gap_to_q(OPEN_GAP)
        for s in SIDES:  # start: hovering above the grasp points, jaws open (placed, no jump)
            p = self.grasp_xy(s)
            p[2] = PLATFORM_TOP + 0.06
            r = self.solve(s, p, q_now=np.array([0.0, -0.6, 0.6, 1.0, 1.6]))
            c.place(s, r.q, q_open)
            self.goal[s] = c.grasp_pose(s)[0]
        for _ in range(int(0.5 * CTRL_HZ)):
            c.step()
            yield
        for s in SIDES:
            yield from self.pick(s)
        self.log(f"both: lift {1000 * FINAL_LIFT:.0f} mm together")
        yield from self.move({s: self.goal[s] + [0, 0, FINAL_LIFT] for s in SIDES}, speed=0.02)
        for _ in range(int(1.0 * CTRL_HZ)):
            c.step()
            yield
        for s in SIDES:
            if s in self.report:
                h = self.cloth_at_jaws(s)
                self.report[s]["jaws_mm_above_platform"] = round(1000 * (c.grasp_pose(s)[0][2] - PLATFORM_TOP), 1)
                self.report[s]["cloth_at_jaws_mm_above_platform"] = round(1000 * h, 1)
                self.report[s]["held_after_lift"] = h > FINAL_LIFT * 0.8
        self.log("done")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stiffness", type=float, default=None, help="fabric bending stiffness (Pa); default limp")
    a = ap.parse_args()
    cell = SewingCell(stiffness=a.stiffness)
    g = Grasper(cell, log=lambda *x: print(f"[{cell.d.time:5.1f}s]", *x, flush=True))
    t = time.time()
    for _ in g.run():
        pass
    print(f"\n{cell.d.time:.1f} s simulated in {time.time() - t:.0f} s")
    for k, v in g.report.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
