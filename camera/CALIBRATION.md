# Arm-camera calibration (do this whenever the camera or the tags move)

From the repo root on the Mac (Jetson reachable, viewer running):

    camera/calib_both.sh                 # both arms: poses around the centre near the machine, fit, write, copy to Jetson
    ARMS=right camera/calib_both.sh      # one arm
    SKIP_SWEEP=1 camera/calib_both.sh    # refit from frames already in calib_data/ (no arm motion)

- Poses: `camera/center_sweep.py` (runs on the Jetson). It starts from a centre pose in front of the machine,
  in the middle of the camera image, and adds the big calib offsets around it (wrist roll held at 0).
- Fit: `camera/fit_handeye.py` (the Dec 7 method). Camera pose, tag offset, tag rotation and the
  shoulder_lift/elbow zero offsets are all fitted from scratch, so moved tags are fine. Wrist roll is set to 0 in
  the arm model because the tag is on wrist_link. The tag offset is measured from grasp_center, so 10-15 cm is normal.
- A calibration file is written only if: position rms < 8 mm, rotation rms < 6 deg, |tag offset| < 20 cm.
- Before running: arms folded at rest (a sagged/extended right arm can brown out when torque comes on).
