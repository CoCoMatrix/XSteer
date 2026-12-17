# robocasa365

The three-node version uses a shared task prompt. Provide INPUT_ROOT/manifest and the corresponding prepared inputs. The preparation tools use ROBOT_DATA, HUMAN_ROOT, PREVIEW_ROOT and OFFICIAL_REPO. Set INPUT_ROOT to an isolated preparation directory. This trainer determines its budget from the manifest.

Training entry is code/job.py. The resource template uses 3 workers with 8 devices per worker.

## Required settings

MODEL, RUN, EMPTY_TEXT_EMB, RUNTIME, WANDB_RUN_ID, INPUT_ROOT.
