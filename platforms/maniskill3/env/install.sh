# Install ManiSkill3 and xsteer into <install-dir>/venv, and the YCB models into
# <install-dir>/data. Verified on an RTX PRO 5000 (Blackwell, driver 580) with Python 3.12 and uv.
# Disk: venv about 6 GB (PyTorch + CUDA wheels), YCB models 26 MB zipped.
set -euo pipefail
ENV_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$ENV_DIR/../../.." && pwd)"
ROOT="$(realpath -m "${1:?usage: install.sh <install-dir>}")"
HF="${HF_ENDPOINT:-https://huggingface.co}"
mkdir -p "$ROOT" && cd "$ROOT"
git clone https://github.com/haosulab/ManiSkill.git
git -C ManiSkill checkout 62ff3a5
uv venv --python 3.12 "$ROOT/venv"
PY="$ROOT/venv/bin/python"
# Blackwell GPUs need the CUDA 12.8 build of PyTorch.
uv pip install --python "$PY" torch==2.11.0 torchvision==0.26.0 \
  --index-url https://download.pytorch.org/whl/cu128
# mplib 0.1.1 (the ManiSkill motion planner) segfaults with numpy 2; the freeze pins numpy 1.26
# with the scipy and opencv releases built for it.
uv pip install --python "$PY" -e ./ManiSkill -e "$REPO[annotation,dev]" -c "$ENV_DIR/runtime-freeze.txt"
mkdir -p "$ROOT/data/assets"
curl -fsSL -o "$ROOT/ycb.zip" "$HF/datasets/haosulab/ManiSkill2/resolve/main/data/mani_skill2_ycb.zip"
"$PY" -c "import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" \
  "$ROOT/ycb.zip" "$ROOT/data/assets"
# SAPIEN renders with Vulkan; ManiSkill looks for assets in $MS_ASSET_DIR/data.
cat > "$ROOT/activate.sh" <<ACT
export VK_ICD_FILENAMES=\${VK_ICD_FILENAMES:-/usr/share/vulkan/icd.d/nvidia_icd.json}
export MS_ASSET_DIR="$ROOT"
source "$ROOT/venv/bin/activate"
ACT
echo "source $ROOT/activate.sh"
