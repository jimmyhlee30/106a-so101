# Cloth pinch with the left arm: status (2026-12-05)

Last session on the robot. Done: D405 camera → left-arm calibration, tracking the 4 cloth tags, and a pinch that slides the lower jaw under the cloth edge. In the last real run the jaw went under the cloth edge, but it slid about 7 cm too far (toward the book) before closing. The slide is now shortened to 2.5 cm past the edge. **The shortened version has only been planned on the computer, not run on the robot.**

## Pipeline

1. **Camera:** `live_view.py` (on the Jetson, `./viewer.sh start`, http://dwijen.local:8080) owns the D405. Every second it writes `/tmp/sewing_latest_color.png` and `depth.npy`.
2. **Cloth tags:** `cloth_markers.py`. Tags 5 (top-left), 7 (top-right), 6 (bottom-left) and 8 (bottom-right) are on the cloth.
   - Their pixel layout is saved once in `cloth_markers.json`. Rerun `cloth_markers.py save IMG` with all 4 decoded if the tags are moved on the cloth.
   - Every frame, the tracker finds decoded tags plus dark tag-shaped blobs inside the white cloth, then fits the layout to them (2D similarity). A tag that can't be decoded still gets labelled, and a hidden tag is predicted from the others.
   - The left pinch point is on the left cloth edge beside tag 5. The right one is on the right edge beside tag 7.
   - Tested on 25 frames, including ones where the arm covers part of the cloth.
3. **Camera → left-arm base:** `arm_left_calib.json`.
   - Tag 4 is on the left arm's wrist link. The arm moved through 21 poses (`handeye_collect.py --big`). The fit solves for the camera pose, the tag offset on the wrist, and offsets for `shoulder_lift` (+23.7°) and `elbow_flex` (+8.3°) between LeRobot degrees and the URDF angles.
   - Error: about 4 mm on the calibration poses and 15 mm on a separate test pose. The cloth comes out flat in the base frame.
   - In code: `urdf_q = radians(lerobot_deg) + dq`, and `p_cam = R · p_base + t`.
   - Intrinsics are approximate (fx = fy = 648.4, principal point 640,360).
   - **Redo the calibration if the arm base or the camera moves.**
4. **Pinch:** `pinch_left.py`, which runs on the Mac with `sim/.venv` because it needs placo and `sim/ik.py`. It drives the arm through `arm_server.py` over ssh.
   - The SO-101 has 5 joints, so the fingers can only point radially from the base. The approach slides along that radial direction.
   - Steps: start off the cloth → down to table height (fingers tilted 40° down, jaw opening vertical, so the fixed jaw is underneath) → slide 2.5 cm past the edge in 5 steps → close → lift 5 cm → hold 4 s → open → back → torque off.
   - The run that reached the cloth used `--tilt 40 --back 0.03`. Smaller tilts can't be reached this close to the base.
   - `--dry` plans without moving.
5. **Arm I/O:** `arm_io.py`. The left arm is the "camera" arm, serial `5B79082903`, calibration id `so101_follower_1`. `Arm.close()` turns torque **off** so people can move the arm by hand.

```bash
# Jetson
cd ~/sewing/camera && ./viewer.sh start
# Mac (repo root)
sim/.venv/bin/python camera/pinch_left.py --dry --tilt 40 --back 0.03   # plan only
sim/.venv/bin/python camera/pinch_left.py --tilt 40 --back 0.03         # real run
```

## Known issues / next steps

- **Run the shorter slide** (`--under 0.025`) and check that it closes just past the edge.
- If it misses up or down, adjust `--jaw-z`: the height of the grasp centre above the cloth surface, default 4 mm. The calibration is good to about ±1.5 cm.
- Correction with tag 4 (`tag4_error`) is written, but only the top-down mode calls it. In the side approach the wrist tag faces away from the camera.
- The D405 sometimes drops off USB (I/O error) and the viewer exits. Restart it with `./viewer.sh start`. If the camera only comes back at 5 fps, restart the viewer again later. `arm_server` now gives up after 5 s without a frame.
- The right arm (`no_camera`, `5AE6058506`) has reversed motors 2 and 3 according to `~/jimmy-so101/arms.py`. It is not calibrated to the camera.
- Old `cloth.py` corner-picking is still the fallback when `cloth_markers.json` is missing.
