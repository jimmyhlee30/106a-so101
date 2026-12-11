"""The simulated sewing cell: scene loading, both arms, IK (placo), jaw-gap control.

  cell = SewingCell(stiffness=None)   # None = limp fabric; or a Young's modulus in Pa (e.g. 5e6)
  r = cell.ik("left", p_world, finger=..., opening=...)   # placo, see ik.py
  cell.set_arm("left", r.q); cell.set_gap("left", 0.004); cell.step(0.02)

Frames: world = desk frame (z = 0 on the desk top, needle at x=0, y=0.20). Each arm's IK works in
its own base frame; this class converts.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from ik import ARM_JOINTS, ArmIK

HERE = Path(__file__).resolve().parent
SCENE = HERE / "scene.xml"
SIDES = ("left", "right")
CTRL_HZ = 50

PLATFORM_TOP = 0.075          # known surface height (m)


class Arm:
    def __init__(self, m: mujoco.MjModel, d: mujoco.MjData, side: str):
        self.side = side
        jids = [m.joint(f"{side}_{j}").id for j in ARM_JOINTS]
        self.qadr = np.array([m.jnt_qposadr[j] for j in jids])
        self.act = np.array([m.actuator(f"{side}_{j}").id for j in ARM_JOINTS])
        self.grip_act = m.actuator(f"{side}_gripper").id
        self.grip_qadr = m.jnt_qposadr[m.joint(f"{side}_gripper").id]
        self.site = m.site(f"{side}_grasp_center").id
        self.gripper_body = m.body(f"{side}_gripper").id
        self.jaw_body = m.body(f"{side}_moving_jaw_so101_v1").id
        base = m.body(f"{side}_base").id
        self.R_wb = d.xmat[base].reshape(3, 3).copy()  # base -> world rotation
        self.p_wb = d.xpos[base].copy()
        self.ik = ArmIK()

    def to_base(self, p=None, v=None):
        if p is not None:
            return self.R_wb.T @ (np.asarray(p, float) - self.p_wb)
        return None if v is None else self.R_wb.T @ np.asarray(v, float)


class SewingCell:
    def __init__(self, stiffness: float | None = None, *, spec=None):
        if spec is None:
            spec = mujoco.MjSpec.from_file(str(SCENE))
        if stiffness:  # bending stiffness needs flex elasticity, which needs the discrete integrator
            fabric = spec.flexes[0]
            fabric.young, fabric.poisson, fabric.thickness = float(stiffness), 0.3, 0.001
            # MuJoCo 4.x has no mjtElastic2D enum; 1 = bend, as in the XML (none, bend, stretch, both)
            fabric.elastic2d = getattr(getattr(mujoco, 'mjtElastic2D', None), 'mjELASTIC2D_BEND', 1)
            spec.option.integrator = mujoco.mjtIntegrator.mjINT_DISCRETE
        self.m = spec.compile()
        self.d = mujoco.MjData(self.m)
        mujoco.mj_forward(self.m, self.d)
        self.arms = {s: Arm(self.m, self.d, s) for s in SIDES}
        a, n = self.m.flex_vertadr[0], self.m.flex_vertnum[0]
        self.vert_bodies = self.m.flex_vertbodyid[a:a + n].copy()
        self.fabric_thickness = 2 * float(self.m.flex_radius[0])
        self.substeps = int(round(1 / (CTRL_HZ * self.m.opt.timestep)))
        self._gap_table = self._measure_gap_table()

    # ------------------------------------------------------------------ kinematics
    def grasp_pose(self, side):
        """World position and 3x3 orientation of the grasp_center site (x finger, y opening)."""
        s = self.arms[side].site
        return self.d.site_xpos[s].copy(), self.d.site_xmat[s].reshape(3, 3).copy()

    def q(self, side):
        return self.d.qpos[self.arms[side].qadr].copy()

    def ik(self, side, p_world, finger=None, opening=None, q_now=None, prefer_finger=None):
        arm = self.arms[side]
        q_now = self.d.ctrl[arm.act].copy() if q_now is None else q_now
        tb = lambda v: None if v is None else arm.to_base(v=v)  # noqa: E731
        return arm.ik.solve(arm.to_base(p=p_world), q_now, finger=tb(finger), opening=tb(opening),
                            prefer_finger=tb(prefer_finger))

    # ------------------------------------------------------------------ gripper
    def _measure_gap_table(self):
        """Jaw-tip gap (m) as a function of the gripper joint angle: the closest distance between
        the fixed and moving jaws' fingertip pieces (the last ~4 cm of each finger), measured on
        the model's jaw collision shapes. Computed once at start-up."""
        m, d = self.m, mujoco.MjData(self.m)
        arm = self.arms["left"]
        gb, jb = arm.gripper_body, arm.jaw_body

        def tips(body):
            R, p = d.xmat[gb].reshape(3, 3), d.xpos[gb]
            return [g for g in range(m.ngeom) if m.geom_group[g] == 5 and m.geom_bodyid[g] == body
                    and (R.T @ (d.geom_xpos[g] - p))[2] < -0.06]

        jr = m.jnt_range[m.joint("left_gripper").id]
        qs = np.linspace(jr[0], 1.0, 60)
        gaps, ft = [], np.zeros(6)
        for q in qs:
            d.qpos[arm.grip_qadr] = q
            mujoco.mj_kinematics(m, d)
            gaps.append(min(mujoco.mj_geomDistance(m, d, a, b, 0.2, ft) for a in tips(gb) for b in tips(jb)))
        return qs, np.maximum(np.array(gaps), 0.0)

    def gap_to_q(self, gap):
        qs, gaps = self._gap_table   # gap grows monotonically with q
        return float(np.interp(gap, gaps, qs))

    def jaw_gap(self, side):
        qs, gaps = self._gap_table
        return float(np.interp(self.d.qpos[self.arms[side].grip_qadr], qs, gaps))

    # ------------------------------------------------------------------ control
    def set_arm(self, side, q):
        self.d.ctrl[self.arms[side].act] = q

    def set_grip_q(self, side, q):
        self.d.ctrl[self.arms[side].grip_act] = q

    def set_gap(self, side, gap):
        self.set_grip_q(side, self.gap_to_q(gap))

    def place(self, side, q, grip_q):
        """Teleport an arm (start-up only), with matching targets so nothing jumps."""
        a = self.arms[side]
        self.d.qpos[a.qadr] = q
        self.d.qpos[a.grip_qadr] = grip_q
        self.set_arm(side, q)
        self.set_grip_q(side, grip_q)
        mujoco.mj_forward(self.m, self.d)

    def step(self, seconds=None):
        n = self.substeps if seconds is None else max(int(round(seconds / self.m.opt.timestep)), 1)
        mujoco.mj_step(self.m, self.d, nstep=n)

    def fabric_xyz(self):
        return self.d.xpos[self.vert_bodies].copy()
