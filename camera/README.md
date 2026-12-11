# Robotic sewing: camera-guided cloth feed

Two SO-101 arms pick up a cloth, slide it under the sewing machine needle, lower the presser lever, and a third
servo presses the foot pedal so the machine sews. It runs as one command with no manual steps. It was tested
working end to end on 2026-12-10.

## What runs where

| Machine | What it does |
|---|---|
| **Mac** (this repo) | Plans every motion: finds the cloth in the camera image, solves the inverse kinematics (IK), and decides the order of moves. Runs `pinch_both.py`. |
| **Jetson** `dwijen@100.87.255.59` (`dwijen.local` at the lab) | Owns all USB devices: the D405 camera and the three servo boards. Runs `arm_server.py` (one per arm, started by the Mac over ssh), `foot_pedal.py`, and the camera viewer. Code lives in `~/sewing/camera`, and Python is `~/lerobot-env/bin/python`. |

The Mac starts `arm_server.py` on the Jetson over ssh and sends it one JSON command per line (`read`, `move`,
`path`, `frame`, `quit`). The `Remote` class in `pinch_left.py` does this.

### Hardware

| Device | Jetson USB port (`/dev/serial/by-id/usb-1a86_USB_Single_Serial_…`) | Notes |
|---|---|---|
| Left arm (`so101_follower_1`) | `5B79082903` | Wrist tag 4, cloth tag 5 is its "near" tag |
| Right arm (`so101_right`) | `5AE6058506` | Wrist tag 3, cloth tag 7 is its "near" tag |
| Foot pedal servo (Diya's 3-joint arm) | `5B79083205` | Motor 1 base, motor 2 shoulder. Press 88°, release 75° |
| D405 depth camera | USB | The viewer writes `/tmp/sewing_latest_color.png` and `/tmp/sewing_latest_depth.npy` |
| Machine tag 9 (17.2 mm AprilTag) | on the sewing machine | Everything near the machine (needle, pedal) is located from this tag |

## One-time setup (Mac)

```bash
git clone https://github.com/jimmyhlee30/106a-so101.git && cd 106a-so101
cd sim && python3.13 -m venv .venv && .venv/bin/pip install -r requirements.txt && cd ..
ssh dwijen@100.87.255.59 true          # set up ssh keys so this needs no password
```

On the Jetson, `~/sewing/camera` must hold the same `arm_server.py`, `arm_io.py`, `foot_pedal.py`, `viewer.sh`,
`cloth_markers.py`, `center_sweep.py` and `arm_*_calib.json` as this folder. After changing any of them, copy
them over with `scp camera/<file> dwijen@100.87.255.59:/home/dwijen/sewing/camera/`. On 2026-12-10 every file
matched the repo except `pinch_left.py` and `platform.json`, which run only on the Mac.

Camera viewer: `ssh dwijen@100.87.255.59 'cd ~/sewing/camera && ./viewer.sh start'`, then open
http://100.87.255.59:8080.

## Run it (all commands from the repo root on the Mac)

```bash
sim/.venv/bin/python -u camera/home_both.py            # 1. both arms to the folded rest pose, torque off
# 2. lay the cloth flat on the platform, about 2-3 cm hanging over both side edges
sim/.venv/bin/python -u camera/pinch_both.py --pedal 1 # 3. connects both arms (~8 s), prints READY
# 4. press Enter  -> the whole sequence runs by itself
```

- **Emergency stop** freezes both arms in place with torque still on:
  `ssh dwijen@100.87.255.59 pkill -9 -f arm_server.py`. Then run `home_both.py`.
- **Stop normally** with Ctrl-C, or `q` + Enter at READY. The arms go home slowly (8°/s) and torque turns off.
- After a run, the arms return to their start pose and it prints READY again. Press Enter for another run.
- Without a terminal you can trigger it with `touch $TMPDIR/sewing_run/go_both`. The let-go file is
  `release_both` in the same folder. Set `SEW_TMP=/some/dir/` to move that folder.

## What one run does

1. **Look.** It takes one camera frame. Tag 9 gives the needle position: tag 9 minus 12.5 cm straight down is the
   needle bottom. The cloth tags give each arm's pinch point, which is a red circle in the viewer.
   "Forward" is the direction from the cloth centre to the needle.
2. **Pinch (both arms at the same time).** Each arm goes to a spot 10 cm to the side of its pinch point,
   2 cm below the cloth top. It then turns the shoulder pan so the open jaws come around the cloth edge (one jaw
   under, one over) and finishes with an IK move onto the pinch point. These moves are one smooth motion. Both
   arms wait for each other, close at the same moment, squeeze, and lift a little. (`plan_side` in
   `pinch_left.py`, `Side.pinch` in `pinch_both.py`.)
3. **Lift straight up.** It lifts to 10.5 cm above the platform along the real table direction. The camera
   measured each arm's "up" axis as tilted 5° from the table, and lifting along the arm's own "up" drifted the
   cloth back toward the camera.
4. **Glide in one motion.** Both arms spread 3 cm apart (tight cloth), glide to the needle line, spread 3 cm
   again right at the needle, then push 9 cm past it. The grips travel 2.4 cm above the needle bottom.
5. **Let go.** The left gripper opens and slides out sideways, then the right gripper opens (only to 35%, because
   the machine is beside it) and backs off.
6. **Presser lever.** The right arm walks pose 1 → up → left → down to the lever as one motion. The points are
   taught relative to tag 9 (see below). It then flicks `wrist_flex` 30° to push the lever down from above.
7. **Right arm out.** It backs out the same way to pose 1, then pose 0.
8. **Sew.** `foot_pedal.py` on the Jetson presses the foot pedal servo to 88° for 5 s, then releases it to 75°
   and turns its torque off.
9. Both arms return to their start pose, and it prints READY.

## Settings (all `pinch_both.py` options, with the defaults that worked)

| Option | Default | Meaning |
|---|---|---|
| `--pedal 1` | 0 | Do steps 5-8. Without it, both arms let go at the end of the glide. |
| `--sew` | 5 | Seconds the foot pedal is pressed. 0 means hold the lever until you let go. |
| `--flick` | 30 | Degrees of `wrist_flex` used to push the lever down |
| `--pedal-path` | `-2,2.5,7.5;-2,7.5,7.5;-2,7.5,5` | Lever path in cm as `fwd,left,up`, relative to the taught pedal point and walked in order. The way out is the reverse. |
| `--spread` / `--spread2` | 0.03 / 0.03 | m each arm moves away from the other: after the lift, and again at the needle |
| `--past` | 0.09 | m the grips go past the needle line |
| `--above` | 0.024 | m above the needle bottom while gliding. 1.3 cm hit the machine and 3.3 cm was too high. |
| `--up` | 0.105 | Lift height above the platform (m) |
| `--needle-shift` | 0 | Moves the glide toward the right arm (m) if the needle isn't centred on the cloth |

Settings in other files:

| Setting | Where | Value |
|---|---|---|
| How far in from the cloth edge each arm grips | `MORE_IN` in `pinch_left.py` | left 4.5 cm, right 1.5 cm |
| Left grip point shift | `plan_side` in `pinch_left.py` | 1 cm toward the camera |
| Gripper open / closed | `GRIP_OPEN`, `GRIP_CLOSED` in `pinch_left.py` | left 45% / 0%, right 70% / 2% |
| Squeeze after closing | `SQUEEZE` in `arm_server.py` (Jetson) | left 85 ticks, right 60 ticks |
| Gripper never opens past 90° | `GRIP_MAX_DEG` in `arm_io.py` | about 69% of the calibrated range. Test it with `test_gripper_cap.py`. |
| Right arm release opening | `RIGHT_RELEASE_OPEN` | 35% |
| Foot pedal angles | `foot_pedal.py --angle 88 --release 75 --hold 5` | Angles from Diya's README (`three-joint-arm`, section 7) |

## Calibration (camera ↔ arms)

Recalibrate whenever the camera or an arm base moves. **Check the arm clamps first**: on 2026-12-10 the right arm
turned 15° in a loose clamp, and every target was off until it was clamped and recalibrated.

```bash
camera/calib_both.sh                 # both arms (arms must start folded at rest)
ARMS=right camera/calib_both.sh      # one arm
```

Each arm moves through a set of poses around a centre pose near the machine. The Jetson saves a frame at each pose,
and `fit_handeye.py` fits the camera pose, the wrist-tag offset, and the shoulder/elbow zero offsets from scratch.
It uses only the poses captured in this run. A fit counts only if it is under 8 mm (rotation under 6°). Otherwise
it captures the poses again, up to 3 times, and **never writes a bad fit**. It writes `arm_{right,left}_calib.json`
and copies them to the Jetson. The last good fits were right 4.5 mm and left 0.9 mm. The frames are in
`calib_data/right_big` and `calib_data/left_big`. More detail is in `CALIBRATION.md`.

## Pedal and lever points

`paddle_point.json` stores two points Jimmy taught by hand: **approach** (pose 1) and **pedal**. Each is saved as
an offset from tag 9 in the camera's view, so they follow the machine if it moves. `pedal_walk.py` turns them into
arm targets with a small step-capped IK that keeps Jimmy's arm shape and never flips the elbow.

- `pedal_walk.py --dry …` plans only (no motion) and prints the targets and joints.
- `pedal_walk.py --stay` is adjust mode: it waits at the pedal for `up 1` / `left 1` / `save` / `done` in
  `$SEW_TMP/pedal_cmd`.
- `pedal_practice.py --reps 3` uses the right arm only, repeating pose 1 → lever → flick → back.

## Other tools

| File | Use |
|---|---|
| `home_both.py [--arm right]` | Arms to the folded rest pose (slow), torque off |
| `foot_pedal.py --hold 3` | Press the sewing pedal once (run on the Jetson) |
| `test_gripper_cap.py` | Checks the gripper can never be commanded past 90° (fake bus, no motion) |
| `fit_handeye.py`, `center_sweep.py`, `calib_both.sh` | Calibration (above) |
| `cloth_markers.py` | Cloth tag detection and the pinch points drawn in the viewer |

## Troubleshooting (all of these happened)

| Symptom | Cause / fix |
|---|---|
| Arms go to clearly wrong places, or cross | An arm base or the camera moved. Tighten the clamp, then `calib_both.sh`. |
| `Missing motor IDs` / no motors found | That arm has no power. Check its power supply. Without power it can drop, which looks like a fast move. |
| `arm server ended` right after starting | The previous server still holds the port. Wait until `ssh dwijen@100.87.255.59 pgrep -f arm_server.py` shows nothing, then retry. |
| Gripper clicks near fully open | It was opening past 90°. That's now capped. Run `test_gripper_cap.py`. |
| Left grip slips | Change the left `SQUEEZE` (`arm_server.py`, copy it to the Jetson), `GRIP_CLOSED`, or `MORE_IN`. |
| Grips hit the machine while gliding | Raise `--above` 0.5 cm at a time. |
| Lever not pushed down | Change `--flick`, or the last number of `--pedal-path` (lower means deeper). |
