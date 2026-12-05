"""Inverse kinematics for one SO-101 arm with placo (the solver LeRobot's RobotKinematics uses).

Each call solves a sequence of quadratic programs (placo.KinematicsSolver):
  - position task:   grasp_center -> target point                     (weight 1.0)
  - axis-align tasks: grasp_center's finger (x) / jaw-opening (y) axes -> wanted directions
                      (only the ones you ask for; weight `axis_weight` = 1e-2)
  - posture task:     pull toward a comfortable pose, weak (weight 1e-6), resolves leftover freedom
  Weights matter because errors are in different units (m vs rad): a 1 mm position error must
  outweigh the posture pull, or the solver settles a few mm short of the target.
  - joint limits:     hard inequality constraints, not clipping
Several start poses are tried (the current pose first); the converged solution closest to the
current pose wins, so the arm doesn't flip to a far-away solution between waypoints.

Frames: everything here is in the arm's own base frame (URDF base_link). SewingCell converts
world <-> base. The URDF is the official SO-101 one plus a "grasp_center" frame that sits exactly
on the MuJoCo site of the same name (checked to < 0.01 mm over random poses).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import placo
URDF = Path(__file__).resolve().parent / "assets/so101/so101_ik.urdf"
ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
FRAME = "grasp_center"
COMFORT = np.array([0.0, -0.6, 0.6, 1.0, 0.0])  # posture bias (rad)
SEEDS = [np.array([pan, lift, elbow, wrist, roll]) for pan in (0.0, 0.8, -0.8)
         for lift, elbow, wrist in ((-0.6, 0.6, 1.0), (-1.2, 1.4, 0.6), (0.0, -0.5, 1.2), (0.5, -1.0, 1.5))
         for roll in (1.6, -1.6)]


@dataclass
class IKResult:
    q: np.ndarray          # 5 arm joint angles (rad)
    pos_err: float         # m
    axis_err: float        # rad, worst of the requested axes
    ok: bool


class ArmIK:
    def __init__(self, pos_tol=5e-4, axis_tol=0.02, axis_weight=1e-2):
        self.robot = placo.RobotWrapper(str(URDF), placo.Flags.ignore_collisions)
        self.solver = placo.KinematicsSolver(self.robot)
        self.solver.mask_fbase(True)
        self.solver.mask_dof("gripper")
        self.solver.enable_joint_limits(True)
        self.solver.enable_velocity_limits(False)
        self.pos_tol, self.axis_tol, self.axis_weight = pos_tol, axis_tol, axis_weight

        self.pos_task = self.solver.add_position_task(FRAME, np.zeros(3))
        self.pos_task.configure("position", "soft", 1.0)
        self.finger_task = self.solver.add_axisalign_task(FRAME, np.array([1.0, 0, 0]), np.array([1.0, 0, 0]))
        self.open_task = self.solver.add_axisalign_task(FRAME, np.array([0, 1.0, 0]), np.array([0, 0, 1.0]))
        self.posture = self.solver.add_joints_task()
        self.posture.set_joints(dict(zip(ARM_JOINTS, COMFORT)))
        self.posture.configure("posture", "soft", 1e-6)
        self.solver.add_regularization_task(1e-9)
        self.lo = np.array([self.robot.model.lower_position_limit[self.robot.get_joint_offset(j)] for j in ARM_JOINTS])
        self.hi = np.array([self.robot.model.upper_position_limit[self.robot.get_joint_offset(j)] for j in ARM_JOINTS])

    # ------------------------------------------------------------------ FK
    def set_q(self, q):
        for n, v in zip(ARM_JOINTS, q):
            self.robot.set_joint(n, float(v))
        self.robot.update_kinematics()

    def fk(self, q) -> np.ndarray:
        """4x4 pose of grasp_center in the arm base frame."""
        self.set_q(q)
        return self.robot.get_T_world_frame(FRAME)

    # ------------------------------------------------------------------ IK
    def _errors(self, target, finger, opening):
        T = self.robot.get_T_world_frame(FRAME)
        pe = float(np.linalg.norm(T[:3, 3] - target))
        ae = 0.0
        for col, want in ((0, finger), (1, opening)):
            if want is not None:
                ae = max(ae, float(np.arccos(np.clip(T[:3, col] @ want, -1, 1))))
        return pe, ae

    def solve(self, target, q_now, finger=None, opening=None, prefer_finger=None, iters=150) -> IKResult:
        """target: point (base frame). finger / opening: unit directions (base frame) for the
        grasp frame's x (finger) and y (jaw opening) axes, or None to leave free.
        prefer_finger: a finger direction to lean toward without requiring it (weak weight, not
        part of the success check): the arm tilts away from it only as much as reach needs."""
        target = np.asarray(target, float)
        self.pos_task.target_world = target
        f_want, f_w = (finger, self.axis_weight) if finger is not None else (prefer_finger, 1e-5)
        for task, want, w, name in ((self.finger_task, f_want, f_w, "finger"),
                                    (self.open_task, opening, self.axis_weight, "opening")):
            if want is None:
                task.configure(name, "soft", 0.0)
            else:
                task.targetAxis_world = np.asarray(want, float) / np.linalg.norm(want)
                task.configure(name, "soft", w)
        finger = None if finger is None else np.asarray(finger, float) / np.linalg.norm(finger)
        opening = None if opening is None else np.asarray(opening, float) / np.linalg.norm(opening)

        q_now = np.asarray(q_now, float)
        best = None
        for i, seed in enumerate([q_now] + SEEDS):
            self.set_q(np.clip(seed, self.lo, self.hi))
            for _ in range(iters):
                self.solver.solve(True)
                self.robot.update_kinematics()
                pe, ae = self._errors(target, finger, opening)
                if pe < self.pos_tol * 0.2 and ae < self.axis_tol * 0.2:
                    break
            q = np.array([self.robot.get_joint(j) for j in ARM_JOINTS])
            pe, ae = self._errors(target, finger, opening)
            ok = pe < self.pos_tol and ae < self.axis_tol
            cost = (not ok, (0 if ok else 1e3 * (pe + 0.05 * ae)) + float(np.linalg.norm(q - q_now)))
            if best is None or cost < best[0]:
                best = (cost, IKResult(q, pe, ae, ok))
            if ok and i == 0:
                break  # converged from the current pose: the most continuous solution, done
        return best[1]
