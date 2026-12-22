# Set up the three-joint SO-101 arm

Use this folder for the arm with wrist motors 4 and 5 disconnected. The
commands below run the base, shoulder, and elbow. They explicitly turn off
gripper control because motor 6 did not respond on this arm.

If you leave shoulder lift unused, add `--skip-shoulder` to every command below.
This selects only `shoulder_pan` (motor 1, the base) and `elbow_flex` (motor 3).
Put only those two joints at mid-range and sweep both during calibration.
Confirm the selection with `info`. For `pose`, pass two angles in base, elbow
order. The calibration is saved to
`calibration/my_follower_3dof_without_shoulder_lift.json`. Support the arm if
the unused shoulder can move freely.

If the arm uses only the base and shoulder, add `--skip-elbow` to every
command below and keep `--skip-shoulder` off. Only motors 1 and 2 need to
respond. Put those two joints at mid-range and sweep both during calibration.
For `pose`, pass two angles in base, shoulder order. This selection saves
its own file at `calibration/my_follower_3dof_without_elbow_flex.json`.

## 1. Open the arm folder and select Python

Run these in your Mac terminal:

```bash
cd /Users/diya/106a-so101/three-joint-arm
export PATH="$PWD/../106a-so101/.env/bin:$PATH"
python --version
```

You should see Python 3.12. The existing environment already has LeRobot, so
you can go straight to step 2. In each new terminal, repeat these commands.

If the existing environment is missing, run these from the same folder once:

```bash
bash setup.sh --lite
source activate.sh
```

`setup.sh` installs Python and LeRobot in this folder's `.env` and generates
`activate.sh`. The `--lite` install is enough for calibration and motor
control. If you install this way, run `source activate.sh` from this folder
in each new terminal in place of the `export PATH` command above.

## 2. Check the motor connection

Connect the arm's power supply and plug the USB controller into your Mac.
Then run:

```bash
python arm.py info --skip-wrist --gripper off
```

Continue when motors 1, 2, and 3 show `OK` and the selected joints are
`shoulder_pan, shoulder_lift, elbow_flex`. Motors 4–6 can show `NO ANSWER`.
If the script cannot find the USB adapter, run `ls /dev/cu.*` and look for a
`usbmodem` or `usbserial` device. You can append `--port` followed by that
device's exact path to each command.

## 3. Calibrate the three joints

Support the arm and keep the loose wrist clear. Start calibration:

```bash
python arm.py calibrate --skip-wrist --gripper off
```

1. If asked whether to use a saved calibration, type `c` and press Enter to
   record a new one.
2. When asked to move the joints to the middle of their range, put the base,
   shoulder, and elbow about halfway between their mechanical endpoints.
   Press Enter.
3. When the script says it is recording, move each of those three joints by
   hand through its usable range, one at a time. Include the base and avoid
   forcing the joints against the stops. Press Enter after sweeping all three.
4. Wait for the calibration saved message. The file for this arm is
   `calibration/my_follower_3dof.json` inside this folder.

## 4. Check the joint readings by hand

```bash
python arm.py read --skip-wrist --gripper off
```

Torque is off during the readout. Support the arm and move one joint at a time
to check that its reading changes. Press Ctrl-C before running the next command.

## 5. Test a small powered move

Start with room for the base to turn. This command moves it 5° relative to its
current position:

```bash
python move.py joint shoulder_pan 5 --skip-wrist --gripper off --speed 10
```

Support the arm as the command ends because torque switches off. For absolute
poses, the arguments to `pose` are base, shoulder, and elbow, in that order, in
degrees. For example, `python move.py pose 0 0 0 --skip-wrist --gripper off --speed 10`
moves all three joints to their calibrated midpoints.

## 6. Return to the calibration home position

Run this from `three-joint-arm` whenever you want the base and shoulder to
return to the pose you held when you pressed Enter at the first calibration
prompt.

```bash
python move.py home --skip-wrist --skip-elbow --gripper off --speed 25
```

## 7. Operate the sewing machine pedal (December 9 setup)

With the sewing machine switched off, run the live readout:

```bash
python arm.py read --skip-wrist --skip-elbow --gripper off
```

Support the arm, keep the base at its calibration home, and lower the shoulder
by hand to the position that presses the pedal. Note the signed
`shoulder_lift` angle, then press Ctrl-C.

Run the home command above to start upright. The current setup uses
`88°`. If the setup changes, replace it with the angle you measure.
Test the motion with the sewing machine still off.

```bash
python move.py pedal --angle 88 --skip-wrist --skip-elbow --gripper off --speed 25
```

The controller holds the base at its calibration home and keeps torque on to
hold the pedal down. Press Enter to return the shoulder upright and end the
command. Add `--hold-seconds 3` for a three-second hold followed by automatic
release. Ctrl-C cuts motor torque. Use the sewing machine's power switch if
the pedal stays down.

For repeated presses on the current setup, use `88°` to press and `75°` to
release. Test with the sewing machine switched off:

```bash
python move.py pedal --angle 88 --release-angle 75 --skip-wrist --skip-elbow --gripper off --speed 25
```

The arm first moves to the release angle. Press Enter to press the pedal and
Enter again to release it. The short stroke is planned over about one second
per direction, plus settling time. A longer stroke can take more time at the
selected speed. The base stays at its calibration home. The shoulder waits
at the release angle between presses. Type `q` at the released prompt to
end the command and switch off arm torque.

If the shoulder falls short of the press target, the command shows its actual
position and keeps torque on until you press Enter to release. The servo's
torque and overload protections still apply.

## 8. Tune the pedal from full press back toward release

The existing `move.py pedal` command still works. Use this separate tool to
start at the tested full press and back off to find the sewing speed you want.
Start with the base at calibration home and test the motion with the sewing
machine switched off.

```bash
python pedal_tune.py --full-press 88 --release-angle 75 --stroke-seconds 1.6
```

The arm first moves to 75°. Press Enter to move to 88°. Then enter absolute
shoulder angles such as `87.5`, `87`, or `86.5`. The arm holds each target
and prints its measured angle. Enter `r` to release to 75° or `q` to release
and quit. Enter the chosen angle again to see whether you can reproduce it
after releasing.

`--stroke-seconds` sets the time for the full shoulder stroke. Shorter
adjustments scale with distance and take at least 0.3 seconds. The tool
schedules positions from a monotonic clock. The measured motion can still
lag under load. Use the chosen angle to set sewing speed and the stroke
duration to control how quickly the pedal moves.
