# robodojo

This run covers the 34 tasks with paired demonstrations, excluding the spelling task dlc. Provide INPUT_ROOT/manifest, INPUT_ROOT/inputs/actions and INPUT_ROOT/prefixes. Rebuild the plan from the verified data with audit.py and check that human hashes match the catalog. The configuration specifies the planned budget.

Training entry is code/job.py. The resource template uses 10 workers with 8 devices per worker.

## Required settings

MODEL, RUN, EMPTY_TEXT_EMB, RUNTIME, WANDB_RUN_ID, INPUT_ROOT.

Fill in plan.template.json and supply the result as RUN/plan.json. Check hashes after relocating data.

Copy inference_contract.json to RUN before staging.
