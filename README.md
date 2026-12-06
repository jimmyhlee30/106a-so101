# 106a-so101: SO-101 arm control (LeRobot)

Scripts to drive an **SO-101 follower arm** (Feetech STS3215 servos) with
[LeRobot](https://github.com/huggingface/lerobot) 0.7, on a **Jetson Nano / Orin Nano**, any Linux PC, or a Mac.

- `arm.py`: driver: auto-detects the port and whether the **gripper** (motor 6) is connected, plus
  `info` / `calibrate` / `read` commands
- `move.py`: smooth, speed-limited motion: single joints, poses, gripper, full demo
- `setup.sh`: one-command install into a self-contained env inside the repo (no system Python/conda changes)
- `calibration/`: this arm's saved calibration (5 joints), installed automatically by `setup.sh`

## Quick start (Jetson)

```bash
git clone https://github.com/jimmyhlee30/106a-so101.git && cd 106a-so101
bash setup.sh
sudo usermod -aG dialout $USER        # only if setup.sh says so; then log out/in once
source activate.sh
python arm.py info                    # port + which motors answer
python move.py joint shoulder_pan 10  # first test: base turns 10 deg
python move.py demo --speed 15        # every joint, then all together, then back to start
```

On a Mac it's the same (`bash setup.sh`, `source activate.sh`). You don't need the dialout step.

> zsh tip: don't paste lines with `# comments` unless you've run `setopt interactivecomments`.

## Commands

| Command | What it does |
|---|---|
| `python arm.py info` | Port, motors 1–6 answering or not, calibration file status |
| `python arm.py calibrate` | Calibrate whatever motors are connected (5 or 6) |
| `python arm.py read` | Torque **off**, live joint readout while you move the arm by hand |
| `python move.py joint <name> <delta>` | Move one joint by `delta` (deg; gripper in %) |
| `python move.py pose p l e wf wr [g]` | Absolute pose in degrees, optional gripper 0–100 |
| `python move.py gripper <0-100>` | Set gripper opening (% of its calibrated range) |
| `python move.py demo` | Each joint both ways → combined poses → smooth all-joint wave → back to start |
| `python tests/motor_check.py --auto --include-lift` | **Moves the arm:** each motor ~10° and back at half force, with cutoffs; PASS/FAIL per motor |
| `python camera_stream.py --device 4 --port 8091` | Stream a camera to `http://<host>:8091` (headless, e.g. Jetson); `--probe` finds the device |

Common options (any position): `--speed 15` (deg/s, default 30), `--port /dev/ttyACM0`
(default: auto, or `$SO101_PORT`), `--gripper auto|on|off` (default auto).

Joint names: `shoulder_pan shoulder_lift elbow_flex wrist_flex wrist_roll gripper`.
Angles: 0° = middle of each joint's calibrated range.

## Calibration

- **5 joints** (gripper not answering) → calibration id `my_follower_5dof`. This arm's file is in
  `calibration/` and installed by `setup.sh`, so the Jetson needs **no recalibration**. The offsets
  also live in the motors, so the same file is valid on any computer.
- **6 joints** (gripper connected) → id `my_follower`. Run `python arm.py calibrate` once:
  1. put every joint mid-range → Enter
  2. move **every** joint through its full range, **including the base (shoulder_pan)** → Enter.
     Check the printed table: each MIN–MAX should be ~1000+ ticks apart. If a joint shows only
     ~10 ticks, it wasn't moved, and that joint will barely move afterwards. Redo it.
- After calibrating on one machine, copy the new `~/.cache/huggingface/lerobot/calibration/robots/so_follower/my_follower.json`
  into `calibration/` and commit it, so the other machine picks it up through `setup.sh`.

## Getting the gripper working

`python arm.py info` shows `motor 6 (gripper): NO ANSWER` until it's fixed:
1. Reseat the cable from the wrist-roll motor (5) to the gripper motor (6); check arm power.
2. If it's still missing, the motor probably has no ID set yet:
   `lerobot-setup-motors --robot.type=so101_follower --robot.port=$(python -c "import arm; print(arm.find_port())")`
   It walks through motors one at a time (gripper first); connect only the motor it asks for.
3. `python arm.py info` should show motor 6 OK → `python arm.py calibrate` (6 motors) → everything
   in `move.py` now includes the gripper automatically.

## Install modes

| | `lite` (default on Jetson/ARM Linux) | `full` (default on Mac/x86) |
|---|---|---|
| Motor control (`arm.py`, `move.py`, `lerobot-calibrate/setup-motors/teleoperate`) | ✅ | ✅ |
| PyTorch (policies, training, datasets) | ❌ (stand-in only) | ✅ (CPU on Linux) |
| Disk space | ~0.5 GB | several GB |

Why lite on Jetson: LeRobot imports PyTorch everywhere, even for plain motor control. On a Jetson,
PyPI's PyTorch is either unavailable (JetPack 4) or comes with several GB of desktop CUDA libraries
the Jetson's GPU can't use. `compat/torch_stub` stands in for those imports. Use `bash setup.sh --full`
to get real (CPU) PyTorch. pip prints "dependency conflicts" warnings in lite mode; that's expected.

## Safety

- Motion is cosine-eased at 50 Hz with a speed cap. LeRobot also refuses any single step > 5°.
- Software joint limits (in `move.py`) sit inside the calibrated ranges, which are also enforced by the motors.
- On start, each motor's goal is set to where it already is, so the arm doesn't jump.
- **Ctrl-C** stops immediately. **When a script ends, torque turns off and the arm goes limp**:
  support it, especially when it's raised.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `Permission denied: /dev/ttyACM0` | `sudo usermod -aG dialout $USER`, then log out/in |
| `No arm found` | Check USB + the arm's power supply; `ls /dev/ttyACM* /dev/ttyUSB*`; pass `--port` |
| Port appears then vanishes (Ubuntu) | `sudo apt remove brltty` |
| `Missing motor IDs: 6` | Gripper; see above, or run with `--gripper off` |
| `Not calibrated for these N motors` | `python arm.py calibrate` (gripper on/off changes the motor set) |
| A joint barely moves | Its calibrated range is tiny; recalibrate, sweeping that joint fully |
| Setup can't reach github.com | It falls back to micro.mamba.pm; or copy `bin/micromamba` from another machine |

## Tests (no hardware)

```bash
python tests/test_motion.py
```
Runs the demo and moves against a simulated arm (with and without gripper). Checks: no step > 5°,
limits respected, every joint moves, and the arm returns to its start pose.

## Simulation

[`sim/`](sim/) has a MuJoCo simulation of the sewing cell: two SO-101 arms, the Janome 311LE, and the
fabric, plus placo IK, a working pick-and-lift, and a plan for what to build next. See [sim/README.md](sim/README.md).

See [docs/PROGRESS.md](docs/PROGRESS.md) for how we got here.
