"""The full sewing demo in one simulated run, in the same order as the real robots (camera/README.md).

  .venv/bin/mjpython demo.py            # 3D viewer (macOS needs mjpython)
  .venv/bin/python demo.py --headless   # no graphics, prints each stage and a summary
  .venv/bin/python demo.py --record demo.mp4 --speed 4   # no window; writes a 4x fast-forward video

  1-3  Pick both side edges and lift      (simple_pick.plan: the cloth is attached, not held by friction)
  4    Lower to the bed and glide the cloth forward until its front edge is past the needle and under the foot
  5    Let go: both jaws open, rise, and back off to the start hover poses
  6    The right arm plans a collision-free path to the presser lever and pushes it down (presser_push.run)
  7    The right arm backs out along the same path
  8    The pedal servo presses the foot pedal for --sew seconds; the needle runs
  9    Summary: where the cloth ended up, lever and foot position, needle cycles

Sim only: nothing here talks to the real arms.
"""
import argparse
import time

import mujoco
import numpy as np

from cell import CTRL_HZ, SIDES
from presser_model import OUTPUT as PRESSER_SCENE, build_scene, read_state
from presser_execute import smooth_trajectory
from presser_push import SafePlanner, run as push_lever
from sewing import DemoCell, compile_path, wait
from simple_pick import DOWN_Z, GRASP, OPEN, UP_Z, plan as pick
from trajectory import eased_samples

GLIDE = 0.05          # m the grips glide forward. Puts the cloth edge ~7 mm past the needle; further and the left jaw hits the head
GLIDE_SPEED = 0.012   # peak reference speed while gliding, m/s
STIFFNESS = 5e6      # fabric bending stiffness, Pa. Limp cloth (0) can't be pushed: it bunches behind the grips
LIFT = 0.02          # m the grips lift the cloth after picking. Higher drags the front edge back
LIFT_OFF = 0.012      # m the open jaws rise above the bed before backing off
FOOT_DOWN = -0.0058   # presser_slide at or below this means the foot is down
LEVER_DOWN = 0.32     # presser_hinge at or above this means the lever is down (fully down is 0.35 rad)


STAGE = ''             # current stage name, shown on recorded frames
VIEW = dict(lookat=[0.02, 0.08, 0.10], distance=0.80, azimuth=60, elevation=-32)


def banner(text):
    global STAGE
    STAGE = text
    print(f'\n=== {text} ===', flush=True)


def record(c, seq, path, speed, fps, size):
    """Run the demo without a window and write every (CTRL_HZ * speed / fps)-th control tick to a video,
    so it plays back `speed` times faster than the simulated time. Planning pauses take no video time."""
    import cv2
    w, h = size
    renderer = mujoco.Renderer(c.m, h, w)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = VIEW['lookat']
    cam.distance, cam.azimuth, cam.elevation = VIEW['distance'], VIEW['azimuth'], VIEW['elevation']
    for codec in ('avc1', 'mp4v'):   # H.264 if this OpenCV build has it, otherwise MPEG-4
        out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, (w, h))
        if out.isOpened():
            break
    else:
        raise RuntimeError(f'OpenCV could not open a video writer for {path}')

    def frame():
        renderer.update_scene(c.d, camera=cam)
        img = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
        label = f'{speed:g}x   {STAGE}'
        for color, thick in (((0, 0, 0), 5), ((255, 255, 255), 2)):
            cv2.putText(img, label, (24, h - 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, thick, cv2.LINE_AA)
        out.write(img)
        return img

    every = CTRL_HZ * speed / fps   # control ticks per video frame
    frames, due = 0, 0.0
    try:
        for k, _ in enumerate(seq):
            if k >= due:
                last = frame()
                frames += 1
                due += every
        for _ in range(2 * fps):        # hold the final scene for 2 s
            out.write(last)
            frames += 1
    finally:
        out.release()
        renderer.close()
    print(f'Wrote {path}: {frames} frames, {frames / fps:.0f} s at {fps} fps ({speed:g}x), codec {codec}')


def toward(start, goal, seconds):
    """Cosine-eased straight line for each arm from start[s] to goal[s], one sample per control tick."""
    n = max(1, round(seconds * CTRL_HZ))
    out = []
    for i in range(1, n + 1):
        a = 0.5 - 0.5 * np.cos(np.pi * i / n)
        out.append({s: start[s] + a * (goal[s] - start[s]) for s in start})
    return out


def right_arm_bodies(m):
    root = m.body('right_base').id
    bodies = set()
    for b in range(m.nbody):
        a = b
        while a:
            if a == root:
                bodies.add(b)
                break
            a = int(m.body_parentid[a])
    return bodies


def right_contacts(c, bodies):
    hits = []
    for k in range(c.d.ncon):
        g1, g2 = map(int, c.d.contact[k].geom)
        b1 = int(c.m.geom_bodyid[g1]) if g1 >= 0 else -1
        b2 = int(c.m.geom_bodyid[g2]) if g2 >= 0 else -1
        if b1 in bodies or b2 in bodies:
            hits.append(tuple(c.m.geom(g).name or f'geom_{g}' if g >= 0 else 'fabric' for g in (g1, g2)))
    return hits


MACHINE = ('head', 'arm_top', 'pillar', 'lever_handle', 'lever_tip')


def execute(c, path):
    """Like sewing.execute, but also stops if either gripper touches the machine above the bed."""
    machine = {c.m.geom(n).id for n in MACHINE}
    grip = {b for a in c.arms.values() for b in (a.gripper_body, a.jaw_body)}
    for targets, qs in path:
        for s in SIDES:
            c.set_arm(s, qs[s])
        c.tick()
        for s in SIDES:
            if np.linalg.norm(c.grasp_pose(s)[0] - targets[s]) > 0.015:
                raise RuntimeError(f'{s}: >15 mm grasp-center tracking error')
        for k in range(c.d.ncon):
            g1, g2 = map(int, c.d.contact[k].geom)
            for g, h in ((g1, g2), (g2, g1)):
                if g in machine and h >= 0 and int(c.m.geom_bodyid[h]) in grip:
                    raise RuntimeError(f'A gripper touched the machine ({c.m.geom(g).name})')
        yield


def cloth_vs_needle(c):
    """How far the cloth's front edge is past the needle (m), and whether cloth also lies behind it."""
    v, n = c.fabric_xyz(), c.needle
    strip = v[np.abs(v[:, 0] - n[0]) < 0.03]
    return strip[:, 1].max() - n[1], strip[:, 1].min() < n[1]


def demo(c, sew_seconds, lift=LIFT):
    c.set_pedal(False)

    banner('1-3. Pick both edges and lift')
    yield from pick(c, lift=lift)

    # Plan steps 4-5 for both arms before moving, like sewing.py does.
    start = {s: c.grasp_pose(s)[0] for s in SIDES}
    down = toward(start, {s: np.array([*p[:2], DOWN_Z]) for s, p in start.items()}, 3.0)
    glide = list(eased_samples(down[-1], hz=CTRL_HZ, speed=GLIDE_SPEED, delta=[0, GLIDE, 0]))
    rise = list(eased_samples(glide[-1], hz=CTRL_HZ, speed=0.02, delta=[0, 0, LIFT_OFF]))
    hover = {s: np.array([*GRASP[s], UP_Z]) for s in SIDES}
    back = toward(rise[-1], hover, 4.0)
    print('Preflight: IK for both arms over every waypoint of steps 4-5', flush=True)
    seeds = {s: c.d.ctrl[c.arms[s].act].copy() for s in SIDES}
    paths = {}
    for name, samples in [('down', down), ('glide', glide), ('rise', rise), ('back', back)]:
        paths[name] = compile_path(c, samples, seeds)
        seeds = paths[name][-1][1]

    banner('4. Lower and glide the cloth under the needle')
    yield from execute(c, paths['down'])
    yield from execute(c, paths['glide'])
    yield from wait(c, 0.5)

    banner('5. Let go and back off')
    for s in SIDES:
        c.d.eq_active[c.m.equality(f'{s}_hold').id] = 0
    g0 = {s: float(c.d.ctrl[c.arms[s].grip_act]) for s in SIDES}
    n = CTRL_HZ // 2
    for i in range(1, n + 1):
        for s in SIDES:
            c.set_grip_q(s, g0[s] + (OPEN - g0[s]) * i / n)
        c.tick()
        yield
    yield from execute(c, paths['rise'])
    yield from execute(c, paths['back'])
    yield from wait(c, 1.0)
    past, behind = cloth_vs_needle(c)
    print(f'Cloth front edge is {past * 1000:.0f} mm past the needle; cloth behind the needle: {behind}')
    if past <= 0 or not behind:
        raise RuntimeError('Cloth is not under the needle after letting go')

    banner('6. Right arm lowers the presser lever')
    yield from push_lever(c, init=False)

    banner('7. Right arm backs out to its start pose')
    # Replan rather than replay the approach backwards: the lever is down now, so the old path can hit it.
    planner = SafePlanner(c)
    way_out = planner.search([paths['back'][-1][1]['right']])
    if way_out is None:
        raise RuntimeError('No collision-free way out for the right arm')
    way_out = np.vstack([smooth_trajectory(np.asarray([a, b]))[1:] for a, b in zip(way_out[:-1], way_out[1:])])
    bodies = right_arm_bodies(c.m)
    for q in way_out:
        c.set_arm('right', q)
        c.tick()
        hits = right_contacts(c, bodies)
        if hits:
            raise RuntimeError(f'Right arm touched something while backing out: {hits[0]}')
        yield
    yield from wait(c, 0.5)
    lever, foot = read_state(c)
    if lever < LEVER_DOWN or foot > FOOT_DOWN:
        raise RuntimeError(f'Presser foot came back up: lever {np.degrees(lever):.1f} deg, foot {foot * 1000:.2f} mm')

    banner(f'8. Pedal on for {sew_seconds:g} s: the machine sews')
    c.set_pedal(True)
    c.sewing = False          # needle stays parked until the pedal is really down
    yield from wait(c, 0.5)
    if c.pedal_angle() < 0.03:
        raise RuntimeError('Pedal servo did not press the pedal')
    c.sewing = True
    yield from wait(c, sew_seconds)
    c.set_pedal(False)
    yield from wait(c, 1.0)
    if c.pedal_angle() >= 0.03:
        raise RuntimeError('Pedal did not come back up')

    banner('9. Summary')
    past, behind = cloth_vs_needle(c)
    lever, foot = read_state(c)
    print(f'Cloth front edge past the needle: {past * 1000:.0f} mm (cloth behind it too: {behind})')
    print(f'Presser lever: {np.degrees(lever):.1f} deg | foot: {foot * 1000:.2f} mm')
    print(f'Needle cycles: {c.cycles} (animation only; the sim has no thread or feed dogs)')
    ok = past > 0 and behind and lever >= LEVER_DOWN and foot <= FOOT_DOWN and c.cycles > 0
    print('DEMO PASSED' if ok else 'DEMO FAILED', flush=True)
    if not ok:
        raise RuntimeError('Final state check failed')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--headless', action='store_true')
    ap.add_argument('--sew', type=float, default=5.0, help='seconds the pedal is pressed (default 5)')
    ap.add_argument('--lift', type=float, default=LIFT, help=f'm the cloth is lifted after the pick (default {LIFT})')
    ap.add_argument('--stiffness', type=float, default=STIFFNESS,
                    help=f'fabric bending stiffness in Pa, 0 = limp (default {STIFFNESS:g})')
    ap.add_argument('--record', metavar='FILE.mp4', help='write a video instead of opening the viewer')
    ap.add_argument('--speed', type=float, default=4.0, help='video fast-forward factor (default 4)')
    ap.add_argument('--fps', type=int, default=30, help='video frame rate (default 30)')
    ap.add_argument('--size', default='1280x720', help='video size WxH (default 1280x720)')
    args = ap.parse_args()

    build_scene()                      # presser_scene.xml = sewing_scene.xml + lever and sliding foot
    c = DemoCell(scene=PRESSER_SCENE, stiffness=args.stiffness or None)
    seq = demo(c, args.sew, args.lift)
    t0 = time.monotonic()
    try:
        if args.record:
            record(c, seq, args.record, args.speed, args.fps, tuple(int(v) for v in args.size.split('x')))
        elif args.headless:
            for _ in seq:
                pass
        else:
            from mujoco import viewer
            with viewer.launch_passive(c.m, c.d) as v:
                v.cam.lookat[:] = VIEW['lookat']
                v.cam.distance, v.cam.azimuth, v.cam.elevation = VIEW['distance'], VIEW['azimuth'], VIEW['elevation']
                done = False
                while v.is_running():
                    t = time.monotonic()
                    with v.lock():
                        if not done:
                            try:
                                next(seq)
                            except StopIteration:
                                done = True
                        else:
                            c.tick()
                    v.sync()
                    time.sleep(max(0.0, 1 / CTRL_HZ - (time.monotonic() - t)))
    finally:
        seq.close()
        c.set_pedal(False)
        c.d.qfrc_applied[:] = 0
    print(f'Wall time: {time.monotonic() - t0:.0f} s')


if __name__ == '__main__':
    main()
