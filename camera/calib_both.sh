#!/bin/bash
# ONE command (repo root, Mac):  camera/calib_both.sh
# Both arms, one at a time: big calibration poses around the centre near the machine (camera-checked centre poses),
# then the Dec-7 fit (camera + tag offset + joint offsets all free) on big + earlier small poses,
# writes camera/arm_{right,left}_calib.json only if the fit is sane, and copies them to the Jetson.
#   SKIP_SWEEP=1 camera/calib_both.sh     -> refit from the frames already collected, no arm motion
#   ARMS=right camera/calib_both.sh       -> one arm only
set -euo pipefail
cd "$(dirname "$0")/.."
J=${JETSON:-dwijen@100.87.255.59}; DATA=calib_data; mkdir -p $DATA
centre() { [ "$1" = right ] && echo "-39.4,-2.4,17.9,0,0" || echo "42.7,-18.4,55.7,-64.1,0"; }
# left: the 14 far-from-camera poses beside the cloth (2026-12-09, tag seen 14/14) in camera/left_offsets.json
poses() { [ "$1" = right ] && echo "--big ${BIG:-12}" || echo "--offsets /tmp/left_offsets.json"; }
ssh $J 'cd ~/sewing/camera && (./viewer.sh status | grep -q running || ./viewer.sh start)'
scp -q camera/center_sweep.py $J:/home/dwijen/sewing/camera/center_sweep.py
scp -q camera/left_offsets.json $J:/tmp/left_offsets.json
# user 2026-12-10: a fit worse than 8 mm is never accepted -> capture the poses again and refit (up to TRIES times).
# Only this run's poses are used (camera may have moved: nothing from earlier sessions).
for arm in ${ARMS:-right left}; do
  ok=""
  for try in $(seq 1 ${TRIES:-3}); do
    if [ -z "${SKIP_SWEEP:-}" ]; then
      echo "== $arm: big poses, capture $try (arm moves)"
      ssh $J "cd ~/sewing/camera && rm -rf /tmp/he_$arm && ARM=$arm PYTHONDONTWRITEBYTECODE=1 timeout 600 ~/lerobot-env/bin/python -u center_sweep.py --start=$(centre $arm) --centre x $(poses $arm) --out /tmp/he_$arm 2>&1 | grep --line-buffered -v Warning"
      rm -rf $DATA/${arm}_big; mkdir -p $DATA/${arm}_big; scp -q "$J:/tmp/he_$arm/*.png" "$J:/tmp/he_$arm/*.npy" "$J:/tmp/he_$arm/poses.json" $DATA/${arm}_big/
    fi
    echo "== $arm: fit"
    if STRICT=1 ARM=$arm sim/.venv/bin/python camera/fit_handeye.py $DATA/${arm}_big --write; then ok=1; break; fi
    echo "== $arm: fit NOT good enough (needs < 8 mm): capturing again"
    [ -n "${SKIP_SWEEP:-}" ] && break
  done
  [ -n "$ok" ] || { echo "== $arm: FAILED after ${TRIES:-3} captures - calibration NOT written"; exit 1; }
done
scp -q camera/arm_right_calib.json camera/arm_left_calib.json $J:sewing/camera/ && echo "calib files copied to the Jetson"
