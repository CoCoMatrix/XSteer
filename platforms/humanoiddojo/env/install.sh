#!/bin/bash
# Install the HumanoidDojo Main runtime for XSteer on a Linux GPU host (verified on RTX PRO 5000
# Blackwell cloud GPU containers, driver 570+, no root-disk space: everything goes under $HUMANOIDDOJO_HOME).
#
#   HUMANOIDDOJO_HOME=/data/humanoiddojo bash env/install.sh   # default ~/.cache/xsteer/humanoiddojo
#
# Steps (each skipped when already done):
#   1  upstream repo  HumanoidDojo-Benchmark @ 93aa863
#   2  envs/eval-sim  CPython 3.11.16 (uv; 3.11.18 unavailable) + environments/conda/sim pins,
#                     public onnxruntime==1.32.0 (the private ORT zip release is gone: 404)
#   3  envs/eval-isaac  isaacsim[all,extscache]==5.1.0.0 from pypi.nvidia.com (~25 GB)
#   4  GEAR-SONIC ONNX + XR1 runtime + full40-render-control scene bundle via hf-mirror,
#      upstream install / assemble / evaluate.py configure + prepare (40 tasks)
#   5  Main 50 Hz demos (HF HumanoidLab/HumanoidDojo, 40 tasks x 50) -> data/npz/<TASK>.npz
#   6  XSteer editable install into envs/eval-sim
set -euo pipefail
W=${HUMANOIDDOJO_HOME:-$HOME/.cache/xsteer/humanoiddojo}
HERE=$(cd "$(dirname "$0")" && pwd)
BENCH=$(cd "$HERE/../../.." && pwd)
mkdir -p $W/{tmp,cache,logs,bin,envs,dl,eval_home/downloads/{xr1/controllers,scenes},data}
cat > $W/env-common.sh <<EOS
export W=$W
export UV_PYTHON_INSTALL_DIR=\$W/uv-python UV_CACHE_DIR=\$W/cache/uv PIP_CACHE_DIR=\$W/cache/pip TMPDIR=\$W/tmp
export UV_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/ UV_HTTP_TIMEOUT=300 UV_LINK_MODE=copy
export HF_ENDPOINT=https://hf-mirror.com HF_HOME=\$W/cache/hf XDG_CACHE_HOME=\$W/cache/xdg
export PROJECT=\$W/HumanoidDojo-Benchmark DOJO_EVAL_HOME=\$W/eval_home DOJO_DATA_HOME=\$W/data
export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PATH=\$W/bin:\$PATH
EOS
source $W/env-common.sh
command -v uv >/dev/null || pip install uv

# 1 upstream
[ -d $PROJECT/.git ] || git clone https://github.com/HumanoidDojo/HumanoidDojo-Benchmark $PROJECT
git -C $PROJECT checkout -q 93aa863

# 2 sim env (hash-free copy of environments/conda/sim/requirements.txt)
if [ ! -x $W/envs/eval-sim/bin/python ]; then
  grep -v -- '--hash' $PROJECT/environments/conda/sim/requirements.txt | sed 's/ \\$//' \
    | grep -v '^\s*$' > $W/dl/sim-req.txt
  uv venv --python 3.11.16 $W/envs/eval-sim
  uv pip install --python $W/envs/eval-sim/bin/python -r $W/dl/sim-req.txt pip
fi
# tools env (dataset conversion) + zstd shim (hosts without the zstd binary)
if [ ! -x $W/envs/tools/bin/python ]; then
  uv venv -q --python 3.11.16 $W/envs/tools
  uv pip install -q --python $W/envs/tools/bin/python pyarrow pandas av pillow numpy zstandard
fi
if ! command -v zstd >/dev/null; then
  cat > $W/bin/zstd <<EOS
#!$W/envs/tools/bin/python
# Minimal zstd CLI shim: "zstd --decompress [--long=N] --stdout FILE".
import sys, zstandard
args=[a for a in sys.argv[1:] if not a.startswith("-")]
with open(args[0],"rb") as f:
    zstandard.ZstdDecompressor(max_window_size=2**31).copy_stream(f, sys.stdout.buffer, read_size=1<<22, write_size=1<<22)
EOS
  chmod +x $W/bin/zstd
fi

# 3 Isaac Sim 5.1 env
if [ ! -x $W/envs/eval-isaac/bin/python ] || ! $W/envs/eval-isaac/bin/python -c "import isaacsim" 2>/dev/null; then
  uv venv --python 3.11.16 $W/envs/eval-isaac
  uv pip install --python $W/envs/eval-isaac/bin/python --extra-index-url https://pypi.nvidia.com \
    --index-strategy unsafe-best-match -r $PROJECT/environments/conda/isaac/requirements.txt pip
fi

# 3b X/GL client libraries Isaac's MDL/Iray + MaterialX plugins need on headless container images
#    (Ubuntu 22.04 packages unpacked under $W/syslibs; sim.py adds them to LD_LIBRARY_PATH)
if [ ! -e $W/syslibs/root/usr/lib/x86_64-linux-gnu/libXt.so.6 ]; then
  mkdir -p $W/syslibs/deb && pushd $W/syslibs/deb >/dev/null
  U=https://mirrors.aliyun.com/ubuntu/pool/main
  for u in libx/libxt/libxt6_1.2.1-1_amd64.deb libs/libsm/libsm6_1.2.3-1build2_amd64.deb \
           libi/libice/libice6_1.0.10-1build2_amd64.deb libg/libglu/libglu1-mesa_9.0.2-1_amd64.deb \
           libg/libglvnd/libopengl0_1.4.0-1_amd64.deb; do
    curl -fsSLO --retry 5 $U/$u
  done
  for f in *.deb; do dpkg-deb -x $f $W/syslibs/root; done
  popd >/dev/null
fi

# 3c five-finger (Wuji) bundles for S01-S04; SONIC weights are the same files as Main's
#    (done after step 4 below, which downloads them)

# 4 controllers, XR1 runtime, scene bundle (upstream downloaders hard-code huggingface.co:
#   fetch from hf-mirror into the expected paths, then let upstream verify the hashes)
M=$HF_ENDPOINT
c(){ [ -s "$1" ] || curl -fL -C - --retry 30 --retry-delay 5 --retry-all-errors -sS -o "$1" "$2"; }
c $DOJO_EVAL_HOME/downloads/xr1/controllers/model_decoder.onnx $M/nvidia/GEAR-SONIC/resolve/6733128a3d8a523b1418b06bca3cdf61c8b0987f/model_decoder.onnx
c $DOJO_EVAL_HOME/downloads/xr1/controllers/model_encoder.onnx $M/nvidia/GEAR-SONIC/resolve/6733128a3d8a523b1418b06bca3cdf61c8b0987f/model_encoder.onnx
S=$M/datasets/HumanoidLab/HumanoidDojo-Scenes/resolve/2414552c6da55a5fd161cbc4ee0964c79456e8d1/scenes/v1.0
c $DOJO_EVAL_HOME/downloads/xr1/xr1-h01-741-v1-assets.tar.gz $S/xr1-h01-741-v1-assets.tar.gz
c $DOJO_EVAL_HOME/downloads/scenes/full40-render-control-assets.tar.gz $S/full40-render-control-assets.tar.gz
cd $PROJECT
python3 -I -B portable/xr1_h01/fetch.py --output $DOJO_EVAL_HOME/downloads/xr1
[ -d $DOJO_EVAL_HOME/xr1-runtime ] || python3 -I -B portable/xr1_h01/install.py \
  --archive $DOJO_EVAL_HOME/downloads/xr1/xr1-h01-741-v1-assets.tar.gz --workspace $DOJO_EVAL_HOME/xr1-runtime
python3 -I -B tools/scenes.py verify --bundle full40-render-control --output $DOJO_EVAL_HOME/downloads/scenes
[ -d $DOJO_EVAL_HOME/full40/bundle ] || python3 -I -B tools/assemble_scene_bundle.py --bundle full40-render-control \
  --archive $DOJO_EVAL_HOME/downloads/scenes/full40-render-control-assets.tar.gz --output $DOJO_EVAL_HOME/full40
export HUMANOIDDOJO_EVAL_CONFIG=$W/eval-config.json
python3 -I -B evaluate.py configure --backend conda --config $W/eval-config.json \
  --reference-runtime $DOJO_EVAL_HOME/xr1-runtime --scene-bundle $DOJO_EVAL_HOME/full40 --workspace $W/evalws \
  --sim-python $W/envs/eval-sim/bin/python --isaac-python $W/envs/eval-isaac/bin/python --gpu 0
[ -f $W/evalws/assets-manifest.json ] || python3 -I -B evaluate.py prepare --tasks \
  H01 H02 H03 H04 H05 H06 H07 H08 H09 H10 O01 O02 O03 O04 O05 O06 O07 O08 O09 O10 \
  R01 R02 R03 R04 R05 R06 R07 R08 R09 R10 I01 I02 I03 I04 I05 I06 I07 I08 I09 I10

for b in fivefinger-cpu fivefinger-render-control; do
  c $DOJO_EVAL_HOME/downloads/scenes/$b-assets.tar.gz $S/$b-assets.tar.gz
  python3 -I -B tools/scenes.py verify --bundle $b --output $DOJO_EVAL_HOME/downloads/scenes
  [ -d $DOJO_EVAL_HOME/$b/bundle ] || python3 -I -B tools/assemble_scene_bundle.py --bundle $b \
    --archive $DOJO_EVAL_HOME/downloads/scenes/$b-assets.tar.gz --output $DOJO_EVAL_HOME/$b
done
cp -n $DOJO_EVAL_HOME/downloads/xr1/controllers/model_{encoder,decoder}.onnx \
  $DOJO_EVAL_HOME/fivefinger-render-control/bundle/sonic/gear_sonic_deploy/policy/release/

# 5 demos (only needed for tools/replay_demos.py and replay-solved Standard entries)
$W/envs/tools/bin/python $HERE/dl_main_data.py "$W"
$W/envs/tools/bin/python $HERE/parquet2npz.py "$W"

# 6 xsteer
uv pip install --python $W/envs/eval-sim/bin/python -e "$BENCH[dev]"
echo "HumanoidDojo runtime ready under $W"
