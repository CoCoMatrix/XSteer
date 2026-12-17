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
export BENCH=robotwin
(cd "$CODE" && sha256sum --check --status release.sha256)
: "${INPUT_ROOT:?}"
: "${PREFIX_ROOT:?}" "${ROBOT_DATA:?}" "${ACTION_STATS:?}"
export SRC="$INPUT_ROOT"
: "${MASTER_ADDR:?}" "${MASTER_PORT:?}" "${RANK:?}" "${WORLD_SIZE:?}" "${RUN:?}" "${BENCH:?}"
export NODE_RANK="$RANK" PODS="$WORLD_SIZE" SLOTS_PER_POD=8 ATTEMPT="$RUN/continuation"
test "$PODS" -eq 5
export W
W=$(mktemp -d)
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export TORCHINDUCTOR_COMPILE_THREADS=1 MAX_JOBS=2 NCCL_DEBUG=WARN
export PYTHONFAULTHANDLER=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export HF_HOME="$W/hf" XDG_CACHE_HOME="$W/xdg" TORCHINDUCTOR_CACHE_DIR="$W/inductor" TRITON_CACHE_DIR="$W/triton"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1 TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=900
mkdir -p "$W"/{repo,site,code,model} "$ATTEMPT"/{logs,progress,receipts}
for ((i=0; i<180; ++i)); do
    if [[ -s "$ATTEMPT/release.json" ]]; then break; fi
    sleep 5
done
test -s "$ATTEMPT/release.json"
exec > >(tee "$W/node.log") 2>&1
trap 'cp "$W/node.log" "$ATTEMPT/logs/node-$NODE_RANK.log"' EXIT
echo "STAGE $BENCH $NODE_RANK $(hostname)"
cp "$CODE/"*.py "$W/code/"
cp "$RUNTIME/ppu-deps.tar" "$W/deps.tar"
expected=$(cat "$RUNTIME/ppu-deps.sha256")
echo "$expected  $W/deps.tar" | sha256sum --check --status
tar -xf "$W/deps.tar" -C "$W/site"
cp -R "$PACKAGE/core/repo/wan_va" "$W/repo/"
cp "$EMPTY_TEXT_EMB" "$W/repo/wan_va/assets/empty_text_emb.pt"
export PYTHONPATH="$W/site:$W/repo:$W/code"
python3 -B "$W/code/patch_train.py" "$W/repo/wan_va/train.py"
cd "$W/repo"
python3 -B "$W/code/verify_attention.py" "$W/repo/wan_va/modules/icl_model.py" --device cuda
cp -r "$MODEL/vae" "$MODEL/transformer" "$W/model/"
test "$BENCH" = robotwin
cp -r "$SRC/manifest" "$W/manifest"
python3 -B "$W/code/stage_prefixes.py"
export LOCAL_CHECKPOINT="$W/parent-checkpoint"
python3 -B "$W/code/stage_resume.py"
python3 -B "$W/code/ready.py"
python3 -m torch.distributed.run --nnodes=5 --nproc-per-node=8 "--node-rank=$NODE_RANK" "--master-addr=$MASTER_ADDR" "--master-port=$MASTER_PORT" "$W/code/job.py"
