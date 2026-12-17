# OpenPI π0.5 subtask and canvas training

This method integrates the existing `pi05-retrain-v2` training implementation: two independent models per platform across five platforms, ten configs in total. Training uses the OpenPI JAX loop at a pinned version; the data provider reads XSteer stage annotations, and training and inference share `conditioning.py`. No data, checkpoints, or third-party model repositories are copied into Git.

| Input condition | Training text | Images |
| --- | --- | --- |
| `subtask` | Subtask description of the stage the current frame belongs to | Current observation cameras |
| `task_canvas` | Overall task description | Current observation cameras + a fixed canvas, the stage's first frame with annotations overlaid |
| `task` | Overall task description | Current observation cameras |

The ten simulation configs use `subtask` and `task_canvas`. Real-robot training (including the `task` condition) is documented in [examples/real_robot/README.md](../../../../examples/real_robot/README.md).

This implementation is v2 with state input enabled. It is not the public PyTorch weights of `policies/pi05_lerobot`, nor the coordinate-text version D. LIBERO uses horizon 10, the other platforms 50; by default the first 5 actions are executed. All models are trained with full parameters; the state is quantile-normalized and then included in the discrete token encoding.

## Environment and paths

The model environment is separate from the core evaluation environment. First configure JAX/Flax/Orbax according to the lock file of the pinned OpenPI checkout, then install this repository; see [env/README.md](env/README.md) for details. The core package does not depend on JAX or PyTorch; the `pi05` extra only adds image, HDF5, Parquet, and video-reading dependencies.

```bash
# Install this repository in the configured model environment; OpenPI/JAX dependencies are managed by that environment.
python -m pip install -e '.[pi05]'

# The HEAD of the OpenPI checkout must be this commit, with no modifications to version-controlled files.
export PI05_OPENPI_ROOT=/path/to/openpi
# 215abfb217dbac7d5f1273282331b9b1866c0479
export PI05_PYTHON=/path/to/model-env/bin/python
export PI05_PREPARED_ROOT=/path/to/prepared
export PI05_BASE_PARAMS=/path/to/pi05_base/params
export PI05_CHECKPOINT_ROOT=/path/to/output/checkpoints
export PI05_WORK_ROOT=/path/to/output/pi05
# Tokenizer download cache.
export OPENPI_DATA_HOME=/path/to/openpi-cache
```

Each platform directory needs `dataset.json`, `norm_stats.json`, and `READY.json`:

```text
$PI05_PREPARED_ROOT/
  robodojo/
  robotwin/
  libero/
  robocasa365/
  robocasa_gr1/
```

Existing prepared data can be read directly, without recomputing statistics or converting training images. Write outputs to a separate location; do not reuse old model runs.

Input indexes, numeric data, source images, and canvases are all read-only; if a canvas has no cache, `source_overlay` is read directly, and no files are written back into the input directories. HDF5 is read per episode, Parquet is cached per row group, video is decoded in chunks by exact frame index, and batch prefetching reduces I/O waits.

If an index still contains absolute paths from another machine, use `--path-map OLD_PREFIX=NEW_PREFIX` to remap them in memory; the flag can be repeated. It does not rewrite the original JSON, change its SHA256, or recompute normalization. For example, when the mount prefix differs:

```bash
bash scripts/pi05/train.sh --config configs/pi05_openpi/libero_subtask.yaml \
  --run libero-subtask-new --check \
  --path-map OLD_PREFIX=NEW_PREFIX
```

## Configs and training commands

Configs are in `configs/pi05_openpi/` at the repository root. By default the ten configs use the settings of the runs actually trained: global batch **64**, single node with **8** GPUs, **30000** steps, seed **42**, a checkpoint every **6000** steps, and the final step is also saved. Do not use `torchrun` or start eight Python processes: OpenPI manages the eight local devices from one process and uses FSDP.

First check a single config without running optimizer steps:

```bash
# Only show the resolved parameters; does not load data, JAX, or weights.
python -m xsteer_learn.methods.pi05_openpi.train \
  --config configs/pi05_openpi/libero_subtask.yaml --inspect

# Preflight on real samples, normalization, tokens, and config; does not create a checkpoint.
bash scripts/pi05/train.sh \
  --config configs/pi05_openpi/libero_subtask.yaml --check
```

The ten production commands are below. The output path is determined by `PI05_CHECKPOINT_ROOT`; run each command as a separate job on a single node with eight GPUs:

```bash
bash scripts/pi05/train.sh --config configs/pi05_openpi/robodojo_subtask.yaml --run robodojo-subtask-openpi-v2
bash scripts/pi05/train.sh --config configs/pi05_openpi/robotwin_subtask.yaml --run robotwin-subtask-openpi-v2
bash scripts/pi05/train.sh --config configs/pi05_openpi/libero_subtask.yaml --run libero-subtask-openpi-v2
bash scripts/pi05/train.sh --config configs/pi05_openpi/robocasa365_subtask.yaml --run robocasa365-subtask-openpi-v2
bash scripts/pi05/train.sh --config configs/pi05_openpi/robocasa_gr1_subtask.yaml --run robocasa-gr1-subtask-openpi-v2

bash scripts/pi05/train.sh --config configs/pi05_openpi/robodojo_task_canvas.yaml --run robodojo-canvas-openpi-v2
bash scripts/pi05/train.sh --config configs/pi05_openpi/robotwin_task_canvas.yaml --run robotwin-canvas-openpi-v2
bash scripts/pi05/train.sh --config configs/pi05_openpi/libero_task_canvas.yaml --run libero-canvas-openpi-v2
bash scripts/pi05/train.sh --config configs/pi05_openpi/robocasa365_task_canvas.yaml --run robocasa365-canvas-openpi-v2
bash scripts/pi05/train.sh --config configs/pi05_openpi/robocasa_gr1_task_canvas.yaml --run robocasa-gr1-canvas-openpi-v2
```

CLI arguments override the config, e.g. `--save-every 3000 --batch 32 --devices 4`. An existing output directory raises an error: use a new `--run`, or use `--resume` for a run created by this method with identical config, code, and data. Checkpoints from the old standalone project can be used for inference, but old runs are not resumed across implementations.

The output directory is:

```text
$PI05_CHECKPOINT_ROOT/xsteer_v2_<platform>_<condition>/<run>/
  training_contract.json
  6000/
  ...
  29999/
```

The training contract records the actual batch, device count, step count, code hash, and the hashes of the input index and statistics. Do not infer the actual parameters of a past run from the template defaults. Check free disk space before saving; do not delete old models to free space.

## Generating new prepared data from legacy indexes

Skip this section if v2 prepared data already exists. This converter consumes the legacy training index and canvas index, reads the source data to compute statistics, and writes only the derived index and statistics to a new `--output-root/<platform>`; the original files are not modified.

```bash
python -m xsteer_learn.methods.pi05_openpi.prepare libero \
  --source-index /path/to/legacy/full_data/libero/dataset.json \
  --canvas-index /path/to/canvas-index.json \
  --output-root /path/to/new-prepared \
  --samples 50000 --workers 8
```

If the episode files in the legacy index are relative paths, `--raw-root` is required; use `--path-map` for changed absolute paths. The converter keeps the eligible episodes/stages already in the original index and restores their stage-end spans; it does not automatically include stages that were previously excluded. It verifies stage membership, frame ranges, and the training split, and rejects the eight held-out Open tasks of RoboDojo. Do not use an evaluation data index as a training index.

Each training frame uses the text of the stage it belongs to; when an action chunk extends past the end of the stage, the stage's last action is repeated instead of crossing into the next stage. RoboTwin joint targets keep the t+1 offset; the other platforms keep their respective v2 action conventions. GR1 uses only the defined 17-dim state and 26-dim action columns.

## Inference and benchmark adapter

`StatefulPolicy` can directly load v2 Orbax checkpoints from the original standalone project; training and inference share the state, image, token, and action conversions. It requires a numeric step directory, bundled norm stats, and `training_contract.json` in the parent directory; v1 is not supported.

This method provides a **bench unified PolicyModel** entry point, like the existing `policies/pi05_lerobot`: `policies/pi05_openpi/`. It uses `xsteer.interface.policy_eval` from the repository root.

```bash
# Model environment; must be able to import xsteer_learn, openpi and xsteer.
BENCH=/path/to/repository-root
LEARN=$BENCH/learn
CKPT=/path/to/checkpoints/xsteer_v2_libero_subtask/my-run/29999

PYTHONPATH="$LEARN/src:$BENCH:$PI05_OPENPI_ROOT/src:$PI05_OPENPI_ROOT/packages/openpi-client/src${PYTHONPATH:+:$PYTHONPATH}" \
  "$PI05_PYTHON" "$BENCH/scripts/serve_policy.py" \
  --policy "$LEARN/policies/pi05_openpi" --port 8002 \
  --set checkpoint="$CKPT" replan_steps=5
```

This is the bench `PolicyModel.act(standard_obs)` interface, not this repository's legacy `S1Policy.act(native_obs, command)` protocol; do not pass this Model directly to `scripts/serve.py` or the legacy `loop.py`. Evaluation should use the bench's own unified evaluation entry point and a matching S2 service.

The standard observation contains `platform`, `images`, `state`, and `steer`. The LIBERO state is the end-effector xyz, axis-angle, and two-finger qpos, 8 dims; quaternion input is wxyz, and the rotation branch used at training time is preserved. The standard `delta_pose` is already multiplied by the OSC physical scale, and the gripper is an opening in `[0,1]`; do not apply the scale conversion twice.

- `subtask` requires `steer.text.level=subtask`.
- `task_canvas` requires `steer.text.level=task`, and `steer.canvas.image_jpeg` must be the actually rendered stage canvas. Providing only canvas metadata is not enough.
- After each sample, the first five steps are executed; the canvas stays fixed between two S2 updates.
- The canvas model uses the overall task text; the subtask in the S2 log does not replace it.

## Verification

```bash
uv sync --extra dev
uv run ruff check .
uv run ruff format --check .
uv run pytest -q
```

The real-data check uses the model environment with `JAX_PLATFORMS=cpu` and does not run optimizer steps:

```bash
"$PI05_PYTHON" -m xsteer_learn.methods.pi05_openpi.check_data \
  --prepared-root "$PI05_PREPARED_ROOT" \
  --openpi-root "$PI05_OPENPI_ROOT" \
  --base-params "$PI05_BASE_PARAMS" \
  --workers 2 --report runs/pi05/preflight.json
```

It checks, for the ten conditions, the schema, index and statistics hashes, that state tokens take effect, action padding at stage boundaries, and that the image, state, and tokens of the same training frame are consistent after passing through the inference adapter. Passing the preflight does not mean the model has been retrained, nor does it imply any SR.

### Verification record for this port

On the existing prepared data, all ten checks across the two conditions passed; for sampled frames, the training-side and inference-side images, state, and tokens are consistent. The input size per platform is below; both conditions share the same index and statistics:

| Platform | Training frames | Episodes |
| --- | ---: | ---: |
| RoboDojo | 1,467,748 | 3,398 |
| RoboTwin | 363,903 | 1,955 |
| LIBERO | 321,307 | 1,980 |
| RoboCasa365 | 27,731,220 | 31,810 |
| RoboCasa GR1 | 5,309,841 | 23,932 |

LIBERO subtask and canvas both passed a CPU shape check of the full parameters, optimizer, EMA, and training gradient graph; legacy-index conversion and statistics generation were also tested separately on a tiny HDF5, with input file hashes unchanged. The 28 core tests, Ruff, the format check, and the dependency lock check passed. This port did not launch additional GPU optimizer training and did not change the existing production evaluation.
