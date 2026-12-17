# libero

The three-node continuation restores epoch 5 at step 6675. It requires a verified parent checkpoint, the matching metric at step 6675 and an external release gate. The parent world size is 80. Set PARENT_JOB_ID to your expected parent ID. Provide INPUT_ROOT/manifest, INPUT_ROOT/latents, INPUT_ROOT/text_cache and INPUT_ROOT/latents.json, and point ROBOT_DATA to the raw episodes. The staged latent inventory must match LATENTS_SHA256. Put the episode cache under RUN/episode_latents. The launch checks the cache and gradient parity before training.

Training entry is code/job80.py. The resource template uses 3 workers with 16 devices per worker.

## Required settings

MODEL, RUN, EMPTY_TEXT_EMB, RUNTIME, WANDB_RUN_ID, INPUT_ROOT, ROBOT_DATA, PARENT_JOB_ID, LATENTS_SHA256.

Fill in plan.template.json and supply the result as RUN/plan.json. Check hashes after relocating data.

The template for the resume gate belongs at RUN/continuation/release.json. Fill it from a verified checkpoint. The source manifest is the pairs.json file. Preserve the parent optimizer, scheduler, RNG and step state.

Copy inference_contract.json to RUN before staging.
