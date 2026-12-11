# Sewing-cell simulation (MuJoCo)

Two SO-101 arms on either side of a Janome 311LE sewing machine. White fabric lies on a flat black
platform level with the machine bed. The goal is for the arms to pick up the fabric and later feed it
under the needle. The machine itself never moves in the sim.

This folder is separate from the real-robot scripts (`../arm.py`, `../move.py`) and does not change them.

## Setup (once)

```bash
cd sim
python3.13 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Run

| Command | What it does | Status |
|---|---|---|
| `.venv/bin/mjpython demo.py` | **The whole demo in one run**, in the same order as the real robots (`camera/README.md`): pick and lift → glide the cloth under the needle → let go → right arm lowers the presser lever → back out → pedal on, needle runs. `--headless` prints each stage and a pass/fail summary (about 4 min). | ✅ works |
| `.venv/bin/python demo.py --record demo.mp4 --speed 4` | The same run with no window, saved as a fast-forward video (`--speed`, `--fps`, `--size 1280x720`). The step name is written on each frame. About 7 min to make a 42 s video. | ✅ works |
| `.venv/bin/mjpython simple_pick.py` | 3D viewer. Each arm in turn goes down at a fixed spot near a side edge, closes its jaws, picks up the cloth and lifts 1 cm. Then both lift 5 cm. | ✅ works |
| `.venv/bin/python simple_pick.py --headless` | The same without graphics. Prints how high the jaws and the cloth ended up. | ✅ works |
| `.venv/bin/python view.py` | 3D viewer with no script running. Move each motor with the sliders (Control panel). `]`/`[` cycle to the wrist cameras. | ✅ works |
| `.venv/bin/python grasp.py` | Friction-only grasp. The jaws must hold the cloth themselves, and it retries with a tighter gap after each slip. | ❌ in progress |

On macOS the scripted viewer (`launch_passive`) needs `mjpython`, which is installed with mujoco.

## Files

| File | Contents |
|---|---|
| `scene.xml` | The world. **Black desk:** top surface at z = 0. **Machine:** blue boxes, with the needle at x=0, y=0.20. **Platform:** top at z = 0.075. **Fabric:** white cloth, 0.216 × 0.384 m, 2 mm thick, edges inextensible. **Arms:** two SO-101s clamped at x = ±0.25. |
| `cell.py` | `SewingCell`: loads the scene, with an optional fabric bending stiffness (`stiffness=` in Pa; default limp). Converts world ↔ arm-base frames, wraps the IK, and maps jaw gap ↔ gripper angle (measured on the real jaw shapes). |
| `ik.py` | Inverse kinematics with **placo**, the QP solver LeRobot's `RobotKinematics` uses. Goals: grasp-point position, jaw-opening and finger directions. Hard joint limits, a weak pull toward a comfortable posture, and restarts from several start poses. Accurate to about 0.01 mm. |
| `simple_pick.py` | The working pick: fixed positions → lower → close → attach → lift. |
| `grasp.py` | Friction-grasp version (not working yet, see next steps). |
| `perception.py` | Fabric detection from a wrist camera: HSV white threshold → project pixels onto the known table plane → side-edge x. **Written but not yet wired into the pick or tested.** |
| `view.py` | Interactive viewer with sliders. |
| `assets/so101/` | Official SO-101 model and URDF from [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) (Apache-2.0, see `LICENSE`), with the additions listed below. |

### Additions to the official SO-101 model
- **Model file:** the scene uses `so101_new_calib_camera.xml`, the official arm with the wrist camera mount.
- **`wrist_cam`:** a camera at the lens. Field of view is 70°, a guess; set it to your camera's spec.
- **`grasp_center`:** a point between the jaw tips, which the IK aims for. It's both a MuJoCo site and a URDF link (`so101_ik.urdf`). It matches the sim to within 0.002 mm.
- **Jaw collision pieces:** 48 convex pieces of the real jaw meshes (made with CoACD, in `assets/jaw_hulls/`). Only these touch the cloth and the platform; the rest of the arm passes through everything.
- **Gripper:** lower joint limit widened from −0.17 to −0.35 rad, because at −0.17 the jaw tips are still 2.3 mm apart and the real gripper closes fully. Torque is halved, like LeRobot's gripper limit.
- **Colors:** black, like the real arms.

## How the full demo works (`demo.py`)
It uses `presser_scene.xml` (made by `presser_model.build_scene()`: the sewing scene plus the presser lever and a sliding foot).
1. **Pick and lift** with `simple_pick.plan`, lifting only 2 cm (`--lift`). A higher lift drags the cloth's front edge back.
2. **Glide** both grips 5 cm forward on the bed. The front edge ends about 7 mm past the needle and under the foot.
   Both arms' IK is checked over every waypoint before anything moves, and the run stops if a jaw touches the machine.
3. **Let go:** the attachments switch off, the jaws open, and both arms rise and go back to their start hover poses.
4. **Presser lever:** `presser_push.run(c, init=False)` plans and pushes the lever down from where the right arm is.
5. **Back out:** the right arm replans its way back with `SafePlanner` (the lowered lever blocks the reversed approach path).
6. **Sew:** the pedal servo presses the pedal for `--sew` seconds and the needle runs.

Limits found while building it:
- **The cloth needs bending stiffness** (`--stiffness`, default 5e6 Pa). Limp cloth can't be pushed: the 10 cm ahead of the grips bunches up and the edge never reaches the needle.
- **The left arm can't glide further than about y = 0.11.** Its gripper hits the underside of the machine head, even when tilted. A longer feed needs the real arm base positions (or flatter, side-on grips like the real pinch).
- **The presser foot doesn't touch the cloth** (class `deco`), and there are no feed dogs, so sewing moves the needle but not the cloth.
- **The lever moves are slow** (`MAX_JOINT_SPEED = 0.12` rad/s in `presser_execute.py`): about 45 s in and 55 s out.

## How the working pick works (`simple_pick.py`)
1. **Start:** both arms hover 3 cm above a point 2 cm inside each side edge, at y = 0.06, with the jaws open.
2. **Lower:** one arm at a time descends until the closed jaw tips will be on the cloth.
3. **Close and attach:** the jaws close, and the cloth point under them is **attached** to the gripper with a MuJoCo `connect` constraint. **This is a sim shortcut, not a friction grip.**
4. **Test lift:** that arm lifts 1 cm, then the other arm does steps 2–4.
5. **Lift:** both lift 5 cm together.

Headless result: jaws end 66 mm above the platform and the cloth at the jaws 55–59 mm.

## Things we measured (worth knowing)
- **Reach is the main limit.** With the fingers pointing down, the arms can grasp *and* lift 6–8 cm only on the back half of the fabric (y ≈ +0.05 to +0.10). Toward the operator (y < 0) they can't get more than about 2 cm above the platform, because the gripper is about 16 cm long from the wrist joint and those spots are too close to the bases.
  - The arm base positions (x = ±0.25, y = 0) were placed by eye from a photo. **Measure the real ones.** Moving the bases a few cm further out would enlarge this area.
- **A 5-joint arm can only tilt its fingers within its own vertical plane.** To keep both jaw tips at the same height, the jaws open horizontally, across that plane (see `opening()` in `simple_pick.py`).
- **The jaw tips change height when the jaws open and close:** about 1 cm. Lowering the arm with the jaws open and then closing leaves the tips about 9 mm above the cloth. Set the height for the closed jaws, or lower while closing.
- **Speed:** the cloth costs the most. At the current 24 mm mesh the sim runs about 1.6× slower than real time. A 16 mm mesh is about 5× slower.

## Assumptions and estimates (verify on the real setup)
| Thing | Value used | Source |
|---|---|---|
| Machine overall size | 383 × 152 × 295 mm | Costco spec (Janome 311 "Arctic Crystal") |
| Work space under the machine's arm | ~165 × 120 mm | review site, not Janome |
| Bed height, needle position, head shape | 75 mm; 100 mm from the left end, 70 mm behind the front | **estimated**: measure |
| Arm base positions/yaw | (±0.25, 0, 0), yaw ±20° toward the fabric | **estimated** from a photo: measure |
| Fabric | 2 mm thick (sim minimum for stable contact), limp | real fabric is thinner |
| Wrist camera FOV | 70° | **guess**: use the camera's spec |

## Next steps (in order)

1. **Wire in detection** (`perception.py`). Before the pick, each arm takes one wrist-camera image at its start pose. It finds the white fabric, projects it onto the plane z = 0.077 (platform + thickness), and gets that side's edge x. Then set the grasp x = edge ∓ 2 cm instead of the hard-coded value. In the sim, compare against the true edge (±0.108 m) and aim for an error under 5 mm. On the real robot the same code needs the real camera's intrinsics and the camera pose from FK; calibrate the camera first.
2. **Better poses.** Choose grasp spots from a reachability map (the arms only lift well around y ≈ 0.05–0.10). Attach 2–3 cloth points per gripper so the cloth doesn't pivot on one point. Then measure the real arm base positions and update `scene.xml`.
3. **Lift, then lower and release.** After the 5 cm lift: lower back to the surface, open the jaws, switch off the attachments (`d.eq_active`), and retreat.
4. **Real friction grasp** (`grasp.py`). Remove the attach shortcut. The jaws should hold the cloth by squeezing it, starting at a gap of 2.1× the thickness (a two-layer fold) and closing 20% tighter after each slip until it holds. Status: the first version closed ~9 mm above the cloth, because the tips rise when the jaws open; `grasp.py` now lowers the arm while closing, but that hasn't been tested yet. Check with `grasp.py` and look at the cloth height near the jaws.
5. **Move to the real arms.** `ik.py` runs as-is on the real robot: same URDF, same solver as LeRobot. Two things are needed:
   - **Joint angles:** the sim uses radians with zero at the URDF zero; `move.py` uses degrees with zero at the middle of each joint's calibrated range. Write that mapping from the calibration file.
   - **Two-arm support:** `arm.py` currently assumes one arm (`find_port` refuses several ports). It needs two ports and two calibration ids.
6. **Feed the fabric.** With the fabric held, move both grippers in +y so the leading edge passes under the needle. Keep the jaws out of a no-go zone around the needle and presser foot.
