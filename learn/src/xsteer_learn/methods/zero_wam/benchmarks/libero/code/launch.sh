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
export BENCH=libero-plus
(cd "$CODE" && sha256sum --check --status release.sha256)
: "${INPUT_ROOT:?}"
: "${ROBOT_DATA:?}" "${PARENT_JOB_ID:?}" "${LATENTS_SHA256:?}"
export SOURCE_RUN="$INPUT_ROOT" INPUT_RUN="$INPUT_ROOT" CACHE_RELEASE="$INPUT_ROOT" EXPECTED_PODS=3
: "${MASTER_ADDR:?}" "${MASTER_PORT:?}" "${RANK:?}" "${WORLD_SIZE:?}" "${RUN:?}" "${BENCH:?}"
export NODE_RANK="$RANK" PODS="$WORLD_SIZE" SLOTS_PER_POD=16 ATTEMPT="$RUN/continuation"
test "$PODS" -eq "${EXPECTED_PODS:?}"
test "$PODS" -eq 3
test "$BENCH" = libero-plus
export W
W=$(mktemp -d)
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export TORCHINDUCTOR_COMPILE_THREADS=1 MAX_JOBS=2 NCCL_DEBUG=WARN
export PYTHONFAULTHANDLER=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export HF_HOME="$W/hf" XDG_CACHE_HOME="$W/xdg" TORCHINDUCTOR_CACHE_DIR="$W/inductor" TRITON_CACHE_DIR="$W/triton"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1 TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=900
mkdir -p "$W"/{repo,site,code,model} "$ATTEMPT"/{logs,progress,receipts}
for ((i=0; i<8640; ++i)); do
    if [[ -s "$ATTEMPT/release.json" ]]; then break; fi
    sleep 5
done
test -s "$ATTEMPT/release.json"
if [[ -n "${PAI_JOB_ID:-}" ]]; then
    python3 -c 'import json,sys; assert json.load(open(sys.argv[1]))["successor"] == sys.argv[2]' "$ATTEMPT/release.json" "$PAI_JOB_ID"
fi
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
cp -r "$INPUT_ROOT/manifest" "$W/manifest"
python3 -B "$W/code/text_cache.py"
python3 -B "$W/code/prepare_libero.py"
python3 -B "$W/code/stage_latents.py" stage "$RUN/episode_latents" "$CACHE_RELEASE/latents.json" --dest "$W/episode_latents" --digest "$LATENTS_SHA256"
export LOCAL_CHECKPOINT="$W/parent-checkpoint"
python3 -B "$W/code/stage_resume.py"
python3 -B "$W/code/ready.py"
python3 -m torch.distributed.run --nnodes="$PODS" --nproc-per-node="$SLOTS_PER_POD" "--node-rank=$NODE_RANK" "--master-addr=$MASTER_ADDR" "--master-port=$MASTER_PORT" "$W/code/check_pair.py" cuda "$ATTEMPT/receipts/ppu-pair.json"
for strategy in full; do
    export PAIR_STRATEGY="$strategy"
    for mode in unsplit reference optimized; do
        export LIBERO_CACHE_MODE="$mode"
        python3 -m torch.distributed.run --nnodes="$PODS" --nproc-per-node="$SLOTS_PER_POD" "--node-rank=$NODE_RANK" "--master-addr=$MASTER_ADDR" "--master-port=$MASTER_PORT" "$W/code/job80.py"
        syncdir="$ATTEMPT/progress/cache-${PAI_JOB_ID:-$MASTER_ADDR}-$strategy-$mode"
        mkdir -p "$syncdir"
        touch "$syncdir/$NODE_RANK"
        for ((i=0; i<360; i++)); do
            ready_count=0
            for ((j=0;j<PODS;j++)); do if [[ -f "$syncdir/$j" ]]; then ((ready_count+=1)); fi; done
            if ((ready_count == PODS)); then break; fi
            sleep 2
        done
        for ((i=0;i<PODS;i++)); do test -f "$syncdir/$i"; done
        if [[ "$mode" != unsplit ]]; then
            report=unsplit-vs-paired.json
            if [[ "$mode" == optimized ]]; then report=model-parity.json; fi
            passed=$(python3 -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["passed"]))' "$ATTEMPT/receipts/$strategy/$report")
            if [[ "$passed" == 0 ]]; then
                test "$strategy" = head_only
                break
            fi
        fi
    done
    if [[ -s "$ATTEMPT/receipts/model-parity.json" ]]; then
        export LIBERO_CACHE_MODE=train
        python3 -m torch.distributed.run --nnodes="$PODS" --nproc-per-node="$SLOTS_PER_POD" "--node-rank=$NODE_RANK" "--master-addr=$MASTER_ADDR" "--master-port=$MASTER_PORT" "$W/code/job80.py"
        break
    fi
done
test -s "$RUN/checkpoints/epoch-10-step-013350/inference_contract.json"
test -s "$RUN/RUN_COMPLETE.json"
