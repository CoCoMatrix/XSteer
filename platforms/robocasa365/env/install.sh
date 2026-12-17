# Install RoboCasa365 and its assets into <install-dir>. Measured on Linux + RTX 4090 with uv 0.8.11:
# Wall time about 1 h 50 min, almost all of it downloads (pip about 39 min, assets about 61 min).
# Disk: venv 6.7 GB + src 12 GB (robocasa assets 10.7 GB); uv cache grew 3.8 GB.
set -euo pipefail
INSTALL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(realpath -m "${1:?usage: install.sh <install-dir>}")"
mkdir -p $ROOT/src && cd $ROOT/src
git clone https://github.com/robocasa/robocasa.git
git -C robocasa checkout 425684d332f135f5b30a40b321f52d15a0fe9250
git clone https://github.com/ARISE-Initiative/robosuite.git
# Use master at 5ce6643 (it still reports 1.5.2). The v1.5.2 tag does not work: it pins
# mink==0.0.5 (numpy<2), but robocasa pins numpy==2.2.5, and it has no JOINT_VELOCITY_LEGACY.
git -C robosuite checkout 5ce6643f3092639d08f7b0f90ed1c6a84f50552c
uv venv --python 3.10 $ROOT/robocasa365
uv pip install --python "$ROOT/robocasa365/bin/python" \
  -e ./robosuite -e ./robocasa -r "$INSTALL_DIR/raw-replay.txt"
PY=$ROOT/robocasa365/bin/python
$PY -m robosuite.scripts.setup_macros
$PY -m robocasa.scripts.setup_macros
# Asset types used by the kitchens (5.2 GB from Box, no login needed). The script asks y/n.
cd $ROOT/src/robocasa
for t in tex tex_generative fixtures_lw objs_objaverse objs_lw; do
  printf 'y\n' | $PY -m robocasa.scripts.download_kitchen_assets --type $t &
done; wait
"$PY" "$INSTALL_DIR/install_semantic_assets.py" robocasa/models/assets/objects
export MUJOCO_GL=egl
