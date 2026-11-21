#!/usr/bin/env bash
# One-time setup: Python 3.12 + LeRobot 0.7 in a self-contained env inside this repo (./.env).
# Works on Jetson (Linux aarch64), Linux x86_64 and macOS. Doesn't touch system Python or conda.
#
#   bash setup.sh            # default: "lite" on Jetson/ARM Linux, "full" elsewhere
#   bash setup.sh --lite     # motor control only, no PyTorch (small, fast, works on any Jetson)
#   bash setup.sh --full     # also install PyTorch (CPU) for LeRobot's learning tools
#
# Then, in every new terminal:   source activate.sh
set -euo pipefail

REPO="$(cd "$(dirname "$0")" && pwd)"
cd "$REPO"
LEROBOT_VERSION="0.7.0"   # arm.py relies on this version's internals; change with care
ENV="$REPO/.env"
export MAMBA_ROOT_PREFIX="$REPO/.mamba"
MM="$REPO/bin/micromamba"

case "$(uname -s)-$(uname -m)" in
  Linux-aarch64)  PLAT=linux-aarch64; MODE=lite ;;
  Linux-x86_64)   PLAT=linux-64;      MODE=full ;;
  Darwin-arm64)   PLAT=osx-arm64;     MODE=full ;;
  Darwin-x86_64)  PLAT=osx-64;        MODE=full ;;
  *) echo "Unsupported platform: $(uname -s)-$(uname -m)"; exit 1 ;;
esac
case "${1:-}" in
  --lite) MODE=lite ;;
  --full) MODE=full ;;
  "") ;;
  *) echo "usage: bash setup.sh [--lite|--full]"; exit 1 ;;
esac
echo ">> platform $PLAT, install mode: $MODE"

# ---------------------------------------------------------------- micromamba
if [ ! -x "$MM" ]; then
  mkdir -p "$REPO/bin"
  for c in "$HOME/so101/bin/micromamba" "$(command -v micromamba 2>/dev/null || true)"; do
    if [ -n "$c" ] && [ -f "$c" ] && [ -x "$c" ] && "$c" --version >/dev/null 2>&1; then cp "$c" "$MM"; break; fi
  done
fi
if [ ! -x "$MM" ]; then
  echo ">> downloading micromamba"
  curl -fL --retry 3 -o "$MM" \
    "https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-$PLAT" \
  || (curl -fLs "https://micro.mamba.pm/api/micromamba/$PLAT/latest" | tar -xj -C "$REPO" bin/micromamba)
  chmod +x "$MM"
fi
[ "$(uname -s)" = Darwin ] && xattr -d com.apple.quarantine "$MM" 2>/dev/null || true
"$MM" --version >/dev/null

# ---------------------------------------------------------------- python env
if [ ! -x "$ENV/bin/python" ]; then
  echo ">> creating Python 3.12 env in .env/"
  "$MM" create -y -p "$ENV" -c conda-forge python=3.12 pip
fi
PY="$ENV/bin/python"
PIP=("$PY" -m pip install --upgrade-strategy only-if-needed)

install_lite() {
  echo ">> installing LeRobot $LEROBOT_VERSION (lite: motor control, no PyTorch)"
  "${PIP[@]}" --no-deps "lerobot==$LEROBOT_VERSION"
  "${PIP[@]}" 'numpy>=2.0,<2.3' 'draccus>=0.11.6,<0.12' 'huggingface-hub>=1.31,<3' 'filelock>=4.2.1,<5' \
    'fsspec>=2023.5' 'requests>=2.32' 'gymnasium>=1.1.1,<2' 'safetensors>=0.4.3,<1' 'packaging>=24.2,<27' \
    'termcolor>=2.4,<4' 'tqdm>=4.66,<5' 'Pillow>=10,<14' 'einops>=0.8,<0.9' \
    'pyserial>=3.5,<4' 'rustypot>=1.13.1,<2' 'deepdiff>=7.0.1,<9'
  # only needed by LeRobot's own CLIs (lerobot-calibrate / lerobot-setup-motors); repo scripts don't need it
  "${PIP[@]}" 'opencv-python-headless>=4.9,<4.14' \
    || echo "!! opencv not installed: lerobot-* CLIs that touch cameras won't import; arm.py/move.py are fine"
  # stand-in so LeRobot's imports of `torch` succeed (it's only used for type hints on this path)
  SITE="$("$PY" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
  for pkg in torch torchvision; do
    if ! "$PY" -c "import $pkg, sys; sys.exit(0 if 'so101stub' not in $pkg.__version__ else 1)" 2>/dev/null; then
      rm -rf "$SITE/$pkg" && cp -r "$REPO/compat/torch_stub/$pkg" "$SITE/$pkg"
    fi
  done
}

install_full() {
  echo ">> installing LeRobot $LEROBOT_VERSION (full, with PyTorch)"
  if [ "$(uname -s)" = Linux ]; then
    # CPU-only PyTorch: PyPI's Linux wheels drag in several GB of desktop CUDA that Jetsons can't use
    # (if that index is unreachable, stop here rather than let pip pull the CUDA build from PyPI)
    "${PIP[@]}" torch torchvision --index-url https://download.pytorch.org/whl/cpu || return 1
  fi
  "${PIP[@]}" "lerobot[feetech]==$LEROBOT_VERSION" || return 1
}

if [ "$MODE" = full ]; then
  install_full || { echo "!! full install failed (often: no PyTorch build for this OS); falling back to lite"; MODE=lite; install_lite; }
else
  install_lite
fi

echo ">> checking imports"
"$PY" -c "import arm, move; print('   arm.py + move.py import OK')"

# ---------------------------------------------------------------- calibration
"$PY" - <<'EOF'
import filecmp, pathlib, shutil
from lerobot.robots.so_follower import SO101FollowerConfig
from arm import SO101Arm
for src in sorted(pathlib.Path("calibration").glob("*.json")):
    dst = SO101Arm(SO101FollowerConfig(port="/dev/null", id=src.stem), use_gripper=True).calibration_fpath
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        shutil.copy(src, dst); print(f">> installed calibration {src.name} -> {dst}")
    elif not filecmp.cmp(src, dst, shallow=False):
        print(f"!! {dst} already exists and differs from repo copy; kept the existing one")
EOF

# ---------------------------------------------------------------- serial access (Linux)
if [ "$(uname -s)" = Linux ]; then
  if ! id -nG | tr ' ' '\n' | grep -qx dialout; then
    echo "!! you're not in the 'dialout' group, so the arm's serial port will be 'Permission denied'. Fix once:"
    echo "     sudo usermod -aG dialout \$USER    # then log out and back in (or reboot)"
  fi
  if command -v dpkg >/dev/null && dpkg -s brltty >/dev/null 2>&1; then
    echo "!! 'brltty' is installed; it can grab USB-serial adapters. If the port vanishes:  sudo apt remove brltty"
  fi
fi

# ---------------------------------------------------------------- activate script
cat > "$REPO/activate.sh" <<ACT
# usage: source activate.sh
conda deactivate 2>/dev/null || true
export PATH="$ENV/bin:\$PATH"
cd "$REPO"
ACT
echo
echo "Done ($MODE install). In every new terminal:"
echo "  source $REPO/activate.sh"
echo "Then:  python arm.py info"
