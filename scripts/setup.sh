#!/usr/bin/env bash
set -euo pipefail

# Setup environment, clone DeFRCN as submodule, install dependencies.

ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
ENV_NAME=${FSOD_ENV_NAME:-fsod_defrcn}
PYTHON_BIN=${PYTHON:-python}

echo "[INFO] Project root: $ROOT_DIR"
echo "[INFO] Conda env name: $ENV_NAME"

cd "$ROOT_DIR"

if command -v conda &>/dev/null; then
  echo "[INFO] Creating conda env..."
  conda env list | grep -E "^$ENV_NAME\s" >/dev/null 2>&1 || conda env create -f env/conda.yml -n "$ENV_NAME"
  # shellcheck disable=SC1091
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate "$ENV_NAME"
  PYTHON_BIN=python
else
  echo "[INFO] Using local virtualenv at .venv"
  # Prefer Python 3.8 for compatibility with Torch 1.12/Detectron2 0.6
  if command -v python3.8 >/dev/null 2>&1; then
    PY_LAUNCH="python3.8"
  else
    PY_LAUNCH="python3"
    # Attempt to install Python 3.8 on Debian/Ubuntu if available
    if command -v apt-get >/dev/null 2>&1; then
      echo "[INFO] Installing Python 3.8 via deadsnakes PPA (requires sudo)"
      sudo apt-get update -y || true
      sudo apt-get install -y software-properties-common || true
      sudo add-apt-repository -y ppa:deadsnakes/ppa || true
      sudo apt-get update -y || true
      sudo apt-get install -y python3.8 python3.8-venv python3.8-distutils || true
      if command -v python3.8 >/dev/null 2>&1; then PY_LAUNCH="python3.8"; fi
    fi
  fi
  if ! command -v "$PY_LAUNCH" >/dev/null 2>&1; then
    if command -v python >/dev/null 2>&1; then PY_LAUNCH="python"; else echo "[ERROR] No python found."; exit 1; fi
  fi
  if [ ! -d .venv ]; then
    "$PY_LAUNCH" -m venv .venv
  fi
  if [ -d .venv/bin ]; then VENV_BIN=.venv/bin; else VENV_BIN=.venv/Scripts; fi
  PYTHON_BIN="$VENV_BIN/python"
  if [ ! -x "$PYTHON_BIN" ] && [ -x "$VENV_BIN/python.exe" ]; then PYTHON_BIN="$VENV_BIN/python.exe"; fi
  PIP="$PYTHON_BIN -m pip"
  # ensure pip exists inside the venv
  if ! $PYTHON_BIN -c "import pip" >/dev/null 2>&1; then
    echo "[INFO] Bootstrapping pip in venv"
    $PYTHON_BIN -m ensurepip --upgrade >/dev/null 2>&1 || true
    if ! $PYTHON_BIN -c "import pip" >/dev/null 2>&1; then
      curl -sS https://bootstrap.pypa.io/get-pip.py -o get-pip.py
      $PYTHON_BIN get-pip.py
      rm -f get-pip.py
    fi
  fi
  $PIP install -U pip setuptools wheel
  $PIP install -r env/requirements.txt || true
fi

echo "[INFO] Python: $PYTHON_BIN"
echo "[INFO] Python version: $($PYTHON_BIN -V)"

# Ensure third_party dir
mkdir -p third_party

# Clone DeFRCN as submodule if possible, otherwise plain clone
if [ ! -d third_party/DeFRCN ]; then
  if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    echo "[INFO] Adding DeFRCN as a git submodule..."
    git submodule add https://github.com/er-muyue/DeFRCN.git third_party/DeFRCN || true
    git submodule update --init --recursive third_party/DeFRCN || true
  else
    echo "[INFO] Not a git repo. Cloning DeFRCN directly..."
    git clone --depth 1 https://github.com/er-muyue/DeFRCN.git third_party/DeFRCN
  fi
else
  echo "[INFO] DeFRCN already present."
  (cd third_party/DeFRCN && git submodule update --init --recursive || true)
fi

echo "[INFO] Installing PyTorch 1.12.1 + CUDA 11.3..."
$PIP install --no-cache-dir torch==1.12.1+cu113 torchvision==0.13.1+cu113 torchaudio==0.12.1 \
  -f https://download.pytorch.org/whl/cu113/torch_stable.html

echo "[INFO] Installing Detectron2 0.6 wheel for cu113 + torch1.12..."
$PIP install --no-cache-dir detectron2==0.6 \
  -f https://dl.fbaipublicfiles.com/detectron2/wheels/cu113/torch1.12/index.html

echo "[INFO] Installing DeFRCN dependencies and package..."
$PIP install --no-cache-dir -r third_party/DeFRCN/requirements.txt || true
$PIP install --no-cache-dir -e third_party/DeFRCN

echo "[INFO] Smoke test for torch and detectron2..."
$PYTHON_BIN - <<'PY'
import torch
import detectron2
print('Torch version:', torch.__version__)
print('CUDA available:', torch.cuda.is_available())
print('Detectron2 version:', detectron2.__version__)
PY

echo "[INFO] Setup complete."
