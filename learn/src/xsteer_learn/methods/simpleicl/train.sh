#!/usr/bin/env bash
# SimpleICL shared_ctx fine-tune on one XSteer platform, one node.
# usage: train.sh <libero|robotwin|robocasa365> <output_dir> [hydra overrides...]
#
# Environment (see README.md):
#   SIMPLEICL_SRC   simple-icl/sim/src at the pinned revision, with this method's configs and patch applied
#   WAN_MODEL       Wan2.2-TI2V-5B directory (transformer, VAE, tokenizer)
#   SIMPLEICL_DATA  prepared datasets (prepare_*.py): $SIMPLEICL_DATA/<platform>/
#   SIMPLEICL_CACHE text-embedding cache, written on first use
#   SICL_INIT       released SimpleICL shared_ctx checkpoint (model.pt) to start from
#   NUM_GPUS        default: all visible GPUs
set -euo pipefail
PLATFORM=$1 OUT=$2; shift 2
HERE=$(cd "$(dirname "$0")" && pwd)
: "${SIMPLEICL_SRC:?}" "${WAN_MODEL:?}" "${SIMPLEICL_DATA:?}" "${SIMPLEICL_CACHE:?}" "${SICL_INIT:?}"
export SIMPLEICL_DATA SIMPLEICL_CACHE SICL_INIT
export PYTHONPATH="$SIMPLEICL_SRC:$HERE${PYTHONPATH:+:$PYTHONPATH}"
NUM_GPUS=${NUM_GPUS:-$(python -c "import torch; print(max(1, torch.cuda.device_count()))")}
COMMON=(task="xsteer_${PLATFORM}_shared_ctx" "model.model_id=$WAN_MODEL" "model.tokenizer_model_id=$WAN_MODEL"
        model.redirect_common_files=false)
mkdir -p "$OUT" "$SIMPLEICL_CACHE/text/$PLATFORM"
if [ ! -f "$SIMPLEICL_CACHE/text/$PLATFORM/.done" ]; then
  CUDA_VISIBLE_DEVICES=0 python -m simpleicl.data.precompute_text_embeds "${COMMON[@]}"
  touch "$SIMPLEICL_CACHE/text/$PLATFORM/.done"
fi
python -m accelerate.commands.launch --use_deepspeed --num_processes "$NUM_GPUS" --num_machines 1 \
  --zero_stage 1 --offload_optimizer_device none --offload_param_device none --mixed_precision bf16 \
  --module train "${COMMON[@]}" model.action_dit_pretrained_path=null "output_dir=$OUT" "$@"
