# Real-robot example: π0.5 on a dual-arm Piper (fold the towel)

This example walks through the whole loop on one real task: recorded teleoperation data →
sub-stage annotations → a prepared training set → a π0.5 model → closed-loop control. It reuses
the simulation pipeline of [`pi05_openpi`](../../src/xsteer_learn/methods/pi05_openpi/README.md)
unchanged; a real robot is one more entry in `REAL_ROBOTS`
([configuration.py](../../src/xsteer_learn/methods/pi05_openpi/configuration.py)).

| Step | What | Code |
|---|---|---|
| 1 | Record episodes in LeRobot v3 | your teleoperation stack |
| 2 | Annotate sub-stages (and optionally a canvas per stage) | the XSteer annotation tools |
| 3 | Clean episodes (keep segments, a task summary) | your cleaning pass |
| 4 | Build the prepared set + normalization | `prepare_real.py` |
| 5 | Train | `scripts/pi05/train.sh --config configs/pi05_real/...` |
| 6 | Run on the robot | [`run_policy.py`](run_policy.py) |

## The robot

Dual Piper arms (leader–follower teleoperation), three RGB cameras, 30 fps.

| Vector | Layout (14 values) | Units |
|---|---|---|
| `observation.state` | left joints 1–6, left gripper, right joints 1–6, right gripper | rad, gripper width in m |
| `action` | the same layout, **absolute** joint / gripper targets | rad, m |

Cameras: `observation.images.camera_head`, `camera_left`, `camera_right` (1280 × 720). The model
sees them as `rgb`, `left_wrist`, `right_wrist`.

Training turns the 12 joint targets into deltas to the current state (`delta_joints`); the two
grippers stay absolute. Inference adds the state back, so the robot always receives absolute
targets.

To add another robot, add an entry to `REAL_ROBOTS` with its `robot_type` (checked against
`meta/info.json`), state / action dimensions, `delta_joints` and camera keys. If the recorded
vectors hold parts the model should never command (a head, a mobile base), set
`native_state_dim` / `native_action_dim` and `state_columns` / `action_columns` to train on a
subset.

## 1. Data

One LeRobot v3 directory per episode (`<raw-root>/<episode_key>/meta/info.json`, one parquet file,
one video per camera), `total_episodes: 1`, 30 fps. Videos may start at a nonzero timestamp.

## 2. Annotations: `steer.jsonl`

One row per sub-stage, plus the annotated first frame of that stage:

```json
{"id": "C02-0001-s0", "episode_key": "0001", "index": 0, "start_s": 0.0, "end_s": 7.4,
 "instruction": "Grab the two near corners of the towel.", "verdict": "ok"}
```

- `verdict` must be `ok` or `fixed`; other rows are ignored.
- `img/<id>.jpg` next to `steer.jsonl` is the stage's annotated first frame (the canvas the
  `task_canvas` model reads).
- Stages are cut on frame boundaries at 30 fps.

## 3. Cleaning census: `census.jsonl`

One row per recorded episode:

```json
{"ds": "C02", "ep": {"episode_key": "0001",
  "quality": {"final": "keep", "keep_segments": [{"start": 0.0, "end": 41.2}]},
  "qwen": {"task_summary": "Fold the towel in half twice."}}}
```

Episodes whose `quality.final` does not start with `keep` are skipped; each stage is clipped to the
kept segment it overlaps most; `task_summary` becomes the task sentence (the stage instruction is
used when it is empty).

## 4. Prepare

```bash
python -m xsteer_learn.methods.pi05_openpi.prepare_real piper --task C02 \
  --annotations <dir with steer.jsonl and img/> --census <census.jsonl> \
  --raw-root <raw episodes> --output-root <prepared>
```

It writes `<prepared>/piper/{dataset.json, norm_stats.json, READY.json}` and never modifies its
inputs. Normalization uses quantiles; a dimension that barely moves in the data (span < 1e-3) gets a
±1 span around its centre, since dividing by a near-zero span turns its rare motion into huge values
and loss spikes. `READY.json` lists the widened dimensions.

## 5. Train

Three conditions, one model each:

| Config | Text | Canvas | Notes |
|---|---|---|---|
| [`piper_fold_towel_subtask.yaml`](../../configs/pi05_real/piper_fold_towel_subtask.yaml) | current sub-stage | — | needs a planner (S2) at run time |
| [`piper_fold_towel_task_canvas.yaml`](../../configs/pi05_real/piper_fold_towel_task_canvas.yaml) | task | stage's annotated first frame | needs a planner (S2) at run time |
| [`piper_fold_towel_task_rtc.yaml`](../../configs/pi05_real/piper_fold_towel_task_rtc.yaml) | task | — | baseline; trained with real-time chunking |

```bash
export PI05_OPENPI_ROOT=<path/to/openpi>   # pinned commit: configuration.OPENPI_COMMIT
export PI05_BASE_PARAMS=<path/to/pi05_base/params>
scripts/pi05/train.sh --config configs/pi05_real/piper_fold_towel_task_rtc.yaml \
  --prepared-root <prepared> --checkpoint-root <checkpoints> --run piper-towel-task-rtc
```

20k steps at batch 64 on 8 GPUs is about 27 epochs of the ~47k annotated frames.
`rtc_max_delay: 10` samples an inference delay of 0–10 steps per training sample: the first
*d* actions enter the action expert as already-committed context and are left out of the loss
([rtc_model.py](../../src/xsteer_learn/methods/pi05_openpi/rtc_model.py)). Checkpoints load
unchanged without RTC.

## 6. Run on the robot

[`run_policy.py`](run_policy.py) is a minimal closed loop: read the cameras and state, predict a
chunk of 50 actions, execute the first `--execute` of them at the recording rate, repeat. Fill in
`Robot.observe()` and `Robot.command()` for your driver.

```bash
python examples/real_robot/run_policy.py --checkpoint <checkpoints>/piper-towel-task-rtc/19999 \
  --prompt "<a task sentence from training>" --execute 15
```

What mattered when we deployed these models:

- **Execute a short prefix of each chunk.** Running all 50 predicted steps open loop (1.7 s at
  30 fps) reacts late and jumps at chunk boundaries; 15–20 steps per prediction worked better.
  Inference takes about 0.18 s on one GPU.
- **Match the recording speed.** The model learned motions at the teleoperation speed; a
  robot-side speed limit far below it (e.g. 10 % vs. 100 %) changes the dynamics it sees.
- **Use a sentence the model has seen.** Pick a frequent `task_summary` from the training set;
  an unseen paraphrase weakens the text condition.
- **Feed what was recorded.** RGB (not BGR), the recording resolution and aspect ratio, the
  14-value state in dataset order, grippers in metres.
- **Check the checkpoint.** `StatefulPolicy` refuses a checkpoint whose normalization file does not
  match its training contract, and a `text_level` other than the one it was trained with.
