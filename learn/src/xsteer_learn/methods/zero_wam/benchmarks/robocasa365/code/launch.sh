#!/usr/bin/env bash
set -euo pipefail
CODE=$(cd "$(dirname "$0")" && pwd)
PACKAGE=$(cd "$CODE/../../.." && pwd)
: "${RUN:?}" "${MODEL:?}" "${RUNTIME:?}" "${EMPTY_TEXT_EMB:?}" "${WANDB_RUN_ID:?}"
test "$RUN" != /
test -d "$RUN"
test -s "$EMPTY_TEXT_EMB"
test -s "$RUNTIME/ppu-deps.sha256"
test -s "$RUNTIME/ppu-deps.tar"
test -d "$MODEL/transformer"
test -d "$MODEL/vae"
export BENCH=robocasa365
(cd "$CODE" && sha256sum --check --status release.sha256)
: "${INPUT_ROOT:?}"
export SRC="$INPUT_ROOT" ATTEMPT="$RUN"
: "${MASTER_ADDR:?}" "${MASTER_PORT:?}" "${RANK:?}" "${WORLD_SIZE:?}"
export NODE_RANK="$RANK" PODS=3
test "$WORLD_SIZE" -eq "$PODS"
export W
W=$(mktemp -d)
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export TORCHINDUCTOR_COMPILE_THREADS=1 MAX_JOBS=2 NCCL_DEBUG=WARN
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export HF_HOME="$W/hf" XDG_CACHE_HOME="$W/xdg" TORCHINDUCTOR_CACHE_DIR="$W/inductor" TRITON_CACHE_DIR="$W/triton"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1 TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=4200
export FFMPEG="$W/ffmpeg"
# ossfs on DLC intermittently fails with EFAULT ("Bad address"): retry every staging step.
R() { local i; for i in 1 2 3 4 5 6 7 8 9 10; do "$@" && return 0; echo "SHELL_RETRY $i: $*" >&2; sleep $((i*3)); done; "$@"; }
R mkdir -p "$W"/{repo,site,code} "$RUN/metrics" "$ATTEMPT"/{logs,progress}
exec > >(tee "$W/node.log") 2>&1
trap 'R cp "$W/node.log" "$ATTEMPT/logs/node-$NODE_RANK.log" || true' EXIT
echo "ROBOCASA_STAGE node=$NODE_RANK host=$(hostname)"
R sh -c 'rm -rf "$2" && cp -r "$1" "$2"' _ "$SRC/manifest" "$W/manifest"
R sh -c 'cp "$1"/*.py "$2"/' _ "$CODE" "$W/code"
expected=$(R cat "$RUNTIME/ppu-deps.sha256")
R sh -c 'cp "$1" "$2" && echo "$3  $2" | sha256sum --check --status' _ "$RUNTIME/ppu-deps.tar" "$W/deps.tar" "$expected"
tar -xf "$W/deps.tar" -C "$W/site"
cp -R "$PACKAGE/core/repo/wan_va" "$W/repo/"
cp "$EMPTY_TEXT_EMB" "$W/repo/wan_va/assets/empty_text_emb.pt"
R sh -c 'cp "$1" "$2" && echo "c7e46fcec401dd990405049d2e2f475e2b397779df2519b544b8aab515195282  $2" | sha256sum --check --status' _ "$RUNTIME/ffmpeg-0.6.0.whl" "$W/ffmpeg.whl"
python3 -B -c 'import os,zipfile,pathlib; z=zipfile.ZipFile(os.environ["W"]+"/ffmpeg.whl"); f=next(i for i in z.namelist() if "/ffmpeg-linux" in i); p=pathlib.Path(os.environ["FFMPEG"]);p.write_bytes(z.read(f));p.chmod(0o755)'
"$FFMPEG" -version
export PYTHONPATH="$W/site:$W/repo:$W/code"
python3 -B "$W/code/patch_train.py" "$W/repo/wan_va/train.py"
cd "$W/repo"
python3 -B -c 'import torch; assert torch.cuda.device_count()==8; print("PPU_ENV",torch.__version__,torch.cuda.get_device_name(0),flush=True)'
python3 -B "$W/code/prefix_stage.py"
args=(--nnodes="$PODS" --nproc-per-node=8 "--node-rank=$NODE_RANK" "--master-addr=$MASTER_ADDR" "--master-port=$MASTER_PORT")
python3 -m torch.distributed.run "${args[@]}" "$W/code/job.py" train
