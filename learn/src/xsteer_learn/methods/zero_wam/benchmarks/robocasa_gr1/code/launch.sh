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
export BENCH=robocasa_gr1
(cd "$CODE" && sha256sum --check --status release.sha256)
export NODE_RANK="${RANK:?}" PODS="${WORLD_SIZE:?}" ATTEMPT="${RUN:?}"
test "$PODS" -eq 5
export W
W=$(mktemp -d)
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export XDG_CACHE_HOME="$W/xdg" TORCHINDUCTOR_CACHE_DIR="$W/inductor" TRITON_CACHE_DIR="$W/triton"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1 TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=900 NCCL_DEBUG=WARN
export TORCHINDUCTOR_COMPILE_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
mkdir -p "$W"/{repo,site,code,model,episode_latents} "$RUN"/{metrics,progress,logs,checkpoints,receipts,episode_latents}
exec > >(tee "$W/node.log") 2>&1
trap 'cp "$W/node.log" "$RUN/logs/node-$NODE_RANK.log"' EXIT
phase() { echo "$1" | tee "$RUN/progress/phase-node-$NODE_RANK.txt"; }
phase staging
test -s "$RUN/plan.json"
cp "$CODE/"*.py "$CODE/release.sha256" "$CODE/launch.sh" "$W/code/"
(cd "$W/code" && sha256sum --check --status release.sha256)
cp "$RUNTIME/ppu-deps.tar" "$W/deps.tar"
echo "$(cat "$RUNTIME/ppu-deps.sha256")  $W/deps.tar" | sha256sum --check --status
tar -xf "$W/deps.tar" -C "$W/site"
cp -R "$PACKAGE/core/repo/wan_va" "$W/repo/"
cp "$EMPTY_TEXT_EMB" "$W/repo/wan_va/assets/empty_text_emb.pt"
export FFMPEG="$W/ffmpeg"
cp "$RUNTIME/ffmpeg-0.6.0.whl" "$W/ffmpeg.whl"
echo "c7e46fcec401dd990405049d2e2f475e2b397779df2519b544b8aab515195282  $W/ffmpeg.whl" | sha256sum --check --status
python3 -c 'import os,zipfile,pathlib; z=zipfile.ZipFile(os.environ["W"]+"/ffmpeg.whl"); f=next(i for i in z.namelist() if "/ffmpeg-linux" in i); p=pathlib.Path(os.environ["FFMPEG"]);p.write_bytes(z.read(f));p.chmod(0o755)'
export PYTHONPATH="$W/site:$W/repo:$W/code"
python3 -B "$W/code/patch_train.py" "$W/repo/wan_va/train.py"
cd "$W/repo"
python3 -B "$W/code/verify_attention.py" "$W/repo/wan_va/modules/icl_model.py" --device cuda
cp -r "$MODEL/vae" "$W/model/"
cp -r "$MODEL/transformer" "$W/model/" &
weights=$!
python3 -c 'import pyarrow.parquet,torch; assert torch.cuda.device_count()==16'
python3 -B "$W/code/prepare.py" episodes
phase prefixes
python3 -B "$W/code/prepare.py" prefixes
phase encoding
workers=()
for ((s=0;s<16;s++)); do python3 -B "$W/code/prepare.py" encode "$s" & workers+=("$!"); done
for p in "${workers[@]}"; do wait "$p"; done
wait "$weights"
phase staging-latents
python3 -B "$W/code/prepare.py" stage
phase training
python3 -m torch.distributed.run --nnodes=5 --nproc-per-node=16 "--node-rank=$NODE_RANK" "--master-addr=${MASTER_ADDR:?}" "--master-port=${MASTER_PORT:?}" "$W/code/job.py"
