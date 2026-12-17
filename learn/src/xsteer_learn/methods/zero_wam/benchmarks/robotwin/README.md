# robotwin

This is the latest length-bucket continuation implementation for 50 tasks. It requires a committed 40-rank checkpoint at an epoch boundary, a matching source manifest and a release gate. It is not a fresh-start configuration. Provide INPUT_ROOT/manifest, INPUT_ROOT/robot_latents, PREFIX_ROOT/prefixes, PREFIX_ROOT/shared_text_verified.json, ROBOT_DATA and ACTION_STATS. The release template intentionally leaves the epoch and step unset.

Training entry is code/job.py. The resource template uses 5 workers with 8 devices per worker.

## Required settings

MODEL, RUN, EMPTY_TEXT_EMB, RUNTIME, WANDB_RUN_ID, INPUT_ROOT, ROBOT_DATA, PREFIX_ROOT, ACTION_STATS.

Fill in plan.template.json and supply the result as RUN/plan.json. Check hashes after relocating data.

The template for the resume gate belongs at RUN/continuation/release.json. Fill it from a verified checkpoint. The source manifest is the episodes.json file. Preserve the parent optimizer, scheduler, RNG and step state.

Copy inference_contract.json to RUN before staging.
