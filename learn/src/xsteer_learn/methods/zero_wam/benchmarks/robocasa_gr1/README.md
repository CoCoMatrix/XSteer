# robocasa_gr1

Provide a complete plan with the external robot root, human root, clip paths, sizes and SHA-256 values. Keep the task names, official prompts and window counts aligned. The loader computes action statistics during staging. The plan template contains no private clip paths or content identifiers.

Training entry is code/job.py. The resource template uses 5 workers with 16 devices per worker.

## Required settings

MODEL, RUN, EMPTY_TEXT_EMB, RUNTIME, WANDB_RUN_ID.

Fill in plan.template.json and supply the result as RUN/plan.json. Check hashes after relocating data.

Copy inference_contract.json to RUN before staging.
