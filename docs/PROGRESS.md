# Progress log

## Summary
- **Goal:** control an SO-101 robot arm without the lab PC; now moving to a Jetson Nano.
- **Software:** LeRobot 0.7 (Hugging Face) in a self-contained Python 3.12 env.
- **Status:**
  - ✅ The computer connects to the arm over USB.
  - ✅ 5 joints calibrated (base, shoulder, elbow, wrist flex, wrist roll).
  - ✅ The arm moves under software control: asked for +10° on the base, measured +9.6°.
  - ✅ A demo moves every joint, one at a time and then all together.
  - ⚠️ The gripper motor (ID 6) doesn't answer yet. The code picks it up automatically once it does.

## What we tried and learned
1. **ROS 2 on macOS (RoboStack):** we built a ROS bridge, but ROS's conda packages and LeRobot need
   conflicting NumPy/OpenCV versions. We dropped ROS and used plain LeRobot, which got us to a moving arm much faster.
2. **Broken Anaconda** (its package solver was missing `libarchive`): we used a standalone micromamba
   instead, kept inside the project folder. `setup.sh` still does this.
3. **GitHub blocked on the Mac's network:** we copied the micromamba program in by hand. `setup.sh` has a fallback download.
4. **Gripper missing (`Missing motor IDs: 6`):** LeRobot's tools insist on all 6 motors, so `arm.py`
   detects the gripper and runs with 5 motors when it's absent.
5. **The base barely moved after calibration:** the base wasn't swept during calibration, so it
   recorded a range of only ~9 ticks. We recalibrated, sweeping every joint fully, and it now spans 728–3319.
6. **Arm jump at startup:** prevented by setting each motor's goal to its current position before
   switching torque on.
7. **zsh `# comments` in pasted commands** caused parse errors. Paste commands without comments.

## Calibration (current, 5 joints, ticks)
| Joint | Min | Max |
|---|---|---|
| shoulder_pan | 728 | 3319 |
| shoulder_lift | 804 | 3194 |
| elbow_flex | 949 | 3201 |
| wrist_flex | 812 | 2880 |
| wrist_roll | full turn | |

## Next steps
1. Run on the Jetson Nano (`bash setup.sh`, then `python move.py demo`).
2. Fix the gripper and run a 6-motor calibration.
3. Leader–follower teleoperation, then record demonstrations for imitation learning.
