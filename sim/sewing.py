
"""Experimental attachment-based sewing demo, NOT a hardware controller.

macOS: mjpython sewing.py
Headless: python sewing.py --headless
Pedal alone: mjpython sewing.py --pedal-test
"""
import argparse
import math
import time
from pathlib import Path

import mujoco
import numpy as np

from cell import CTRL_HZ, SIDES, SewingCell
from simple_pick import DOWN_Z, plan as pick_plan
from trajectory import eased_samples

HERE = Path(__file__).resolve().parent
ALIGN = 0.040       # initial cloth edge nominally 30 mm before needle
STRAIGHT = 0.020    # first experimental seam segment, m
TURN = math.radians(15)
SECOND = 0.015
FEED_SPEED = 0.005  # peak reference speed m/s
NEEDLE_CLEARANCE = 0.035  # coarse grasp-center guard, not full collision avoidance
PEDAL_COMMAND = 0.85


class DemoCell(SewingCell):
    def __init__(self, scene=None, stiffness=None):
        spec = mujoco.MjSpec.from_file(str(scene or HERE / 'sewing_scene.xml'))
        for s in SIDES:
            e = spec.add_equality()
            e.name, e.type, e.objtype = f'{s}_hold', mujoco.mjtEq.mjEQ_CONNECT, mujoco.mjtObj.mjOBJ_BODY
            e.name1, e.name2, e.active = f'{s}_gripper', 'fabric_0', False
        super().__init__(stiffness, spec=spec)
        self.servo = self.m.actuator('pedal_servo_cmd').id
        self.needle_act = self.m.actuator('needle_cmd').id
        self.pedal_q = self.m.jnt_qposadr[self.m.joint('pedal_hinge').id]
        self.needle = self.d.site_xpos[self.m.site('needle_point').id].copy()
        self.phase = 0.0
        self.sewing = False
        self.cycles = 0

    def ik(self, side, p_world, *args, **kwargs):
        r = super().ik(side, p_world, *args, **kwargs)
        if not r.ok or not np.all(np.isfinite(r.q)):
            raise RuntimeError(f'{side}: IK failed at {np.round(p_world, 4)}, error={r.pos_err:.4f} m')
        return r

    def set_pedal(self, on):
        self.sewing = bool(on)
        self.d.ctrl[self.servo] = PEDAL_COMMAND if on else 0.0
        if not on:
            self.d.ctrl[self.needle_act] = 0.0
            self.phase = 0.0

    def pedal_angle(self):
        return float(self.d.qpos[self.pedal_q])

    def tick(self):
        # Read actual pedal displacement from the passive hinge, not servo command.
        # This speed mapping is illustrative, not calibrated to the Janome.
        u = np.clip((self.pedal_angle() - 0.03) / 0.13, 0.0, 1.0)
        if self.sewing and u > 0:
            self.phase += 2 * math.pi * 3.0 * u / CTRL_HZ
            if self.phase >= 2 * math.pi:
                self.cycles += 1
                self.phase %= 2 * math.pi
            self.d.ctrl[self.needle_act] = -0.018 * (0.5 - 0.5 * math.cos(self.phase))
        else:
            self.d.ctrl[self.needle_act] = 0.0
        self.step()


def opening(c, side, p):
    rad = p[:2] - c.arms[side].p_wb[:2]
    norm = np.linalg.norm(rad)
    if norm < 1e-6:
        raise RuntimeError('Target too close to arm-base axis')
    return np.array([-rad[1], rad[0], 0.0]) / norm


def compile_path(c, samples, seeds, *, guard=True):
    """Check both arm IK targets before executing any part of this stage."""
    path = []
    seeds = {s: q.copy() for s, q in seeds.items()}
    for targets in samples:
        qs = {}
        for s in SIDES:
            p = targets[s]
            if guard and np.linalg.norm(p[:2] - c.needle[:2]) < NEEDLE_CLEARANCE:
                raise RuntimeError(f'{s}: target too close to needle')
            r = c.ik(s, p, opening=opening(c, s, p), prefer_finger=[0, 0, -1], q_now=seeds[s])
            if np.max(np.abs(r.q - seeds[s])) > 0.12:
                raise RuntimeError(f'{s}: IK joint jump; inspect path')
            qs[s] = r.q.copy()
        path.append((targets, qs))
        seeds = qs
    return path


def execute(c, path, *, require_pedal=False):
    for targets, qs in path:
        if require_pedal and c.pedal_angle() < 0.03:
            raise RuntimeError('Pedal released or servo contact failed')
        for s in SIDES:
            c.set_arm(s, qs[s])
        c.tick()
        for s in SIDES:
            if np.linalg.norm(c.grasp_pose(s)[0] - targets[s]) > 0.015:
                raise RuntimeError(f'{s}: >15 mm grasp-center tracking error')
        yield


def wait(c, seconds):
    for _ in range(round(seconds * CTRL_HZ)):
        c.tick()
        yield


def pedal_test(c):
    c.set_pedal(True)
    yield from wait(c, 2)
    print(f'Pressed pedal angle: {c.pedal_angle():.3f} rad; needle cycles: {c.cycles}')
    if c.pedal_angle() < 0.03:
        raise RuntimeError('Servo did not depress pedal')
    c.set_pedal(False)
    yield from wait(c, 1)
    print(f'Released pedal angle: {c.pedal_angle():.3f} rad')
    if c.pedal_angle() >= 0.03:
        raise RuntimeError('Pedal did not return to released position')


def sewing_plan(c):
    c.set_pedal(False)
    print('Pick: original attachment-based routine')
    yield from pick_plan(c)
    start = {s: c.grasp_pose(s)[0] for s in SIDES}
    # Use the existing closed-jaw grasp height instead of feeding while lifted.
    # Lower each arm from the actual lifted pose at the same fractional rate.
    n = 150
    lower = []
    for i in range(1, n + 1):
        a = 0.5 - 0.5 * math.cos(math.pi * i / n)
        lower.append({s: p + [0, 0, a * (DOWN_Z - p[2])] for s, p in start.items()})
    stages = [('Lower', lower, False)]
    start = lower[-1]
    for name, kwargs, sew in [
        ('Align at needle', dict(delta=[0, ALIGN, 0]), False),
        ('Straight feed', dict(delta=[0, STRAIGHT, 0]), True),
        ('Pivot about needle', dict(pivot=c.needle, angle=TURN), False),
        ('Second feed', dict(delta=[0, SECOND, 0]), True),
    ]:
        samples = list(eased_samples(start, hz=CTRL_HZ, speed=FEED_SPEED, **kwargs))
        stages.append((name, samples, sew))
        start = samples[-1]
    print('Preflight: checking both arms over all planned waypoints')
    seeds = {s: c.d.ctrl[c.arms[s].act].copy() for s in SIDES}
    paths = []
    for name, samples, sew in stages:
        path = compile_path(c, samples, seeds)
        seeds = path[-1][1]
        paths.append((name, path, sew))
    try:
        for name, path, sew in paths:
            print(name)
            c.set_pedal(sew)
            if sew:
                # Confirm the mechanical pedal reaches its threshold with fabric stationary.
                # The needle stays parked during engagement; then enable animation.
                c.sewing = False
                yield from wait(c, 0.5)
                if c.pedal_angle() < 0.03:
                    raise RuntimeError('Servo failed to press pedal')
                c.sewing = True
            else:
                yield from wait(c, 0.5)
                if c.pedal_angle() >= 0.03:
                    raise RuntimeError('Pedal did not release; aborting motion')
            yield from execute(c, path, require_pedal=sew)
        c.set_pedal(False)
        yield from wait(c, 0.5)
        # Release the virtual attachments before opening the jaws.
        for s in SIDES:
            c.d.eq_active[c.m.equality(f'{s}_hold').id] = 0
            c.set_grip_q(s, 0.3)
        yield from wait(c, 0.5)
        print(f'Done: {c.cycles} simulated needle cycles (not verified stitches).')
    finally:
        c.set_pedal(False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--headless', action='store_true')
    ap.add_argument('--pedal-test', action='store_true')
    args = ap.parse_args()
    c = DemoCell()
    seq = pedal_test(c) if args.pedal_test else sewing_plan(c)
    try:
        if args.headless:
            for _ in seq:
                pass
        else:
            from mujoco import viewer
            with viewer.launch_passive(c.m, c.d) as v:
                v.cam.lookat[:] = [0, 0, 0.09]
                v.cam.distance, v.cam.azimuth, v.cam.elevation = 0.85, 65, -38
                while v.is_running():
                    t = time.monotonic()
                    with v.lock():
                        try:
                            next(seq)
                        except StopIteration:
                            c.tick()
                    v.sync()
                    time.sleep(max(0.0, 1 / CTRL_HZ - (time.monotonic() - t)))
    finally:
        seq.close()
        c.set_pedal(False)


if __name__ == '__main__':
    main()
