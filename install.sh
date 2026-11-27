#!/usr/bin/env bash
# One-shot installer for a new workstation (Ubuntu 22.04 + ROS 2 Humble).
#
#   ./install.sh                     # workspace at ~/task_verifier_ws
#   ./install.sh /path/to/ws         # or build inside an existing colcon workspace
#   TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu ./install.sh   # CPU-only torch
#
# Default torch build is CUDA 12.8 (runs on NVIDIA driver >= 525). For a newer
# driver/GPU you can pick another index, e.g. .../whl/cu130 (driver >= 580).
#
# Creates <ws>/.venv (with --system-site-packages so rclpy etc. stay visible),
# pip-installs torch there, links this package into <ws>/src and builds it.
# Afterwards:  source <ws>/setup_verifier.bash
set -euo pipefail

PKG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WS="$(realpath -m "${1:-$HOME/task_verifier_ws}")"
ROS_DISTRO="${ROS_DISTRO:-humble}"
# ROS 2 Humble is built for the SYSTEM python; never use a conda/pyenv python3 here.
PY=/usr/bin/python3
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"

if [ ! -f "/opt/ros/${ROS_DISTRO}/setup.bash" ]; then
  echo "ERROR: /opt/ros/${ROS_DISTRO} not found. Install ROS 2 ${ROS_DISTRO} first." >&2
  exit 1
fi
HAVE_ENSUREPIP=1
if ! "$PY" -c "import venv, ensurepip" 2>/dev/null; then
  HAVE_ENSUREPIP=0
  echo "NOTE: python3-venv (ensurepip) not installed; will bootstrap pip with get-pip.py."
  echo "      (Preferred, if you have sudo: sudo apt install python3-venv)"
fi
if [ -n "${CONDA_PREFIX:-}" ]; then
  echo "NOTE: conda env '${CONDA_DEFAULT_ENV:-?}' is active; ignoring it and using $PY."
fi
# ROS setup scripts reference unset variables; don't let `set -u` trip on them
set +u; source "/opt/ros/${ROS_DISTRO}/setup.bash"; set -u

echo ">> Workspace: $WS"
mkdir -p "$WS/src"
if [ "$(realpath "$PKG_DIR/..")" != "$(realpath "$WS/src")" ]; then
  ln -sfn "$PKG_DIR" "$WS/src/task_verifier"
fi

if [ ! -d "$WS/.venv" ]; then
  echo ">> Creating venv $WS/.venv"
  if [ "$HAVE_ENSUREPIP" = 1 ]; then
    "$PY" -m venv --system-site-packages "$WS/.venv"
  else
    "$PY" -m venv --system-site-packages --without-pip "$WS/.venv"
    GETPIP="$(mktemp -d)/get-pip.py"
    curl -fsSL https://bootstrap.pypa.io/get-pip.py -o "$GETPIP" \
      || wget -qO "$GETPIP" https://bootstrap.pypa.io/get-pip.py
    "$WS/.venv/bin/python" "$GETPIP" -q
    rm -f "$GETPIP"
  fi
fi
touch "$WS/.venv/COLCON_IGNORE"
source "$WS/.venv/bin/activate"
python -m pip install -q --upgrade pip
python -m pip install -r "$PKG_DIR/requirements.txt" \
  --index-url "$TORCH_INDEX_URL" --extra-index-url https://pypi.org/simple

echo ">> Building"
cd "$WS"
python -m colcon build --packages-select task_verifier

cat > "$WS/setup_verifier.bash" <<EOF
# source this in every terminal that runs the verifier
source /opt/ros/${ROS_DISTRO}/setup.bash
source "$WS/.venv/bin/activate"
source "$WS/install/setup.bash"
EOF

echo ">> Self-test"
set +u; source "$WS/setup_verifier.bash"; set -u
python -c "import torch; print('torch', torch.__version__, '| cuda:', torch.cuda.is_available())"
ros2 run task_verifier verify_image "$PKG_DIR"/test/data/*.png

cat <<EOF

Done. In each terminal:
    source $WS/setup_verifier.bash
    ros2 launch task_verifier verifier.launch.py image_topic:=/your/wrist/image_raw
EOF
