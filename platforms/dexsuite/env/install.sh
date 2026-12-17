# Install DexSuite (Genesis) and xsteer into <install-dir>/venv. Verified on an RTX PRO 5000
# (Blackwell, driver 580) with Python 3.12 and uv: about 20 min, mostly the PyTorch download.
# Disk: venv about 6 GB (PyTorch + CUDA wheels), DexSuite source with assets about 1.5 GB.
set -euo pipefail
ENV_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$ENV_DIR/../../.." && pwd)"
ROOT="$(realpath -m "${1:?usage: install.sh <install-dir>}")"
mkdir -p "$ROOT" && cd "$ROOT"
git clone https://github.com/anashoussaini/Dexsuite.git
git -C Dexsuite checkout b18fdf267708e4f3b671fc22272b270784495691
uv venv --python 3.12 "$ROOT/venv"
PY="$ROOT/venv/bin/python"
# Blackwell GPUs need the CUDA 12.8 build of PyTorch.
uv pip install --python "$PY" torch==2.11.0 torchvision==0.26.0 \
  --index-url https://download.pytorch.org/whl/cu128
uv pip install --python "$PY" -e ./Dexsuite -c "$ENV_DIR/runtime-freeze.txt"
uv pip install --python "$PY" -e "$REPO[annotation,dev]"
# Headless rendering uses the NVIDIA EGL driver; pyglet must not look for an X server.
cat > "$ROOT/activate.sh" <<ACT
export PYOPENGL_PLATFORM=egl PYGLET_HEADLESS=1 PYNPUT_BACKEND=dummy
source "$ROOT/venv/bin/activate"
ACT
echo "source $ROOT/activate.sh"
