# Policy evaluation: using the unified interface

This document explains how to evaluate a policy with the unified interface: how to integrate a new model, start a server, run an evaluation, and where the results go. The formal interface contract is in Section 6 of [Interfaces](specs/interfaces.md).

## 1. Structure

```
Simulation env (one per platform)             Model env (one per policy)
PlatformAdapter  reset / step / scoring
      │
PolicyIO        native obs → standard obs ──▶  policies/<name>/model.py
                standard action → adapter.step ◀──  returns action chunk
      │                                   (same process, or websocket + msgpack server)
Eval loop run_episode → results.jsonl, videos
```

- **There is only one environment side**: reset, step and scoring all go through each platform's `PlatformAdapter`, the same one `check_task` uses. `platforms/<p>/policy_io.py` only converts observations and actions.
- **One directory per model on the policy side**: `policies/<name>/`. The model runs in its own environment and does not need the simulator installed.
- The eval loop, result format and videos are the same for all policies.

## 2. Platform action types

Set your policy's `action_type` to a mode supported by the platform. Each link points
to the adapter that defines the observation fields and translates actions.

| Platform | Action types |
|---|---|
| [RoboDojo](../platforms/robodojo/policy_io.py) | `joint`, `ee` |
| [RoboTwin](../platforms/robotwin/policy_io.py) | `joint`, `ee` |
| [LIBERO](../platforms/libero/policy_io.py) | `delta_ee`, `ee` |
| [RoboCasa365](../platforms/robocasa365/policy_io.py) | `delta_ee`, `ee` |
| [RoboCasa GR1](../platforms/robocasa_gr1/policy_io.py) | `joint`, `ee` |

## 3. Integrating a new policy

Copy `policies/demo/` and edit `model.py` and `deploy.yml`:

```python
from xsteer.interface.policy_eval import PolicyModel


class Model(PolicyModel):
    # "joint" / "ee" / "delta_ee"; the platform switches to the matching control mode
    action_type = "ee"
    # True when the model keeps its own observation history (see below)
    observe_every_step = False

    def __init__(self, config):  # config is deploy.yml; load weights here
        super().__init__(config)

    def reset(self, seed=None):  # clear in-episode state; sampling models reset their RNG from seed
        ...

    def act(self, obs):  # return an action chunk: one dict per control step
        ...

    def observe(self, obs):  # called only when observe_every_step=True
        ...
```

**Observation `obs`** (`xsteer-obs/1`):
- `instruction`: the task instruction. Imitate entries use the same instruction as the Instruct track.
- `demo`: demonstration metadata for Imitate, otherwise `None`.
- `images`: `{"head" | "left_wrist" | "right_wrist" ...: H×W×3 uint8 RGB}`;
- `state`: `<arm>_joint_pos`, `<arm>_gripper` (opening from 0 to 1, 1 is fully open), `<arm>_ee_pose` (xyz + wxyz);
- `step`;
- `steer`: the command sent by S2, `None` when there is none.

**Action**: one dict per step; every arm must be given, and only one type may be used:

| Type | Keys |
|---|---|
| `joint` | `<arm>_joint_pos` + `<arm>_gripper` |
| `ee` | `<arm>_ee_pose` (7) + `<arm>_gripper` |
| `delta_ee` | `<arm>_delta_pose` (6, dxyz + axis-angle) + `<arm>_gripper` |

A platform can also declare its own state and command fields (`Embodiment.extra_state` / `extra_action`), e.g. RoboCasa365's `base_pose` and `base_motion`. Extra commands are all optional; if not sent, that part stays still.

`<arm>_ee_pose` is the pose the platform reports in observations and accepts for IK; `Embodiment.ee_frame` states exactly what it means. A policy trained on a platform's data can send actions in its training format directly, with no coordinate conversion of its own.

**`observe_every_step`**: video models such as VPP2 need to see every frame. When set to True, while an action chunk executes, the loop passes each new observation to `observe()` after every step; the observation from the last step of the chunk goes to the next `act()`. This way each observation reaches the model exactly once, matching the behavior of the official RoboDojo client.

## 4. Starting a server and running an evaluation

**Model environment** (any machine with a GPU), from the repo root:

```bash
python scripts/serve_policy.py --policy demo --port 8000              # a name under policies/
python scripts/serve_policy.py --policy <dir> --port 8000             # or a path to a policy directory; the port opens after loading finishes
python scripts/serve_policy.py --policy <dir> --set seed=2            # override a value in deploy.yml
```

**Simulation environment** (RoboDojo's Isaac environment), from the RoboDojo source root:

```bash
# Try two Semantic entries in the development suite
python $XSTEER_REPO/scripts/evaluate.py --platform robodojo --s1 <host>:8000 \
  --suite dev --entry robodojo-semantic-classify-objects-a robodojo-semantic-classify-objects-b \
  --seeds 2 --video --run-id my-semantic-classify

# Native task, to match the policy's published results
python $XSTEER_REPO/scripts/evaluate.py --platform robodojo --s1 <host>:8000 \
  --native-task stack_blocks --seeds 10 --video --run-id my-native

# No server: load the policy directly into the simulation process (policy dependencies must be installed in the simulation env)
python $XSTEER_REPO/scripts/evaluate.py --platform robodojo --s1-policy demo \
  --native-task stack_blocks --seeds 1 --max-steps 24
```

| Argument | Description |
|---|---|
| `--max-steps` | If omitted, uses the platform's own limit, e.g. 550 steps for stack_blocks, 1100 steps for classify_objects |
| `--seeds N` | Take the first N seeds of each entry; `--native-task` uses seeds 0 to N-1 |
| `--video` | Save one mp4 per episode: head camera on the left, two wrist cameras on the right, played at the control frequency (requires `ffmpeg` on the system) |
| `--run-id` | When rerunning with the same id, skip (entry, seed) pairs that already have results |

## 5. Evaluation tracks

Each platform's frozen tracks share one file, `suites/<platform>/v1.0.json`
([RoboTwin example](../suites/robotwin/v1.0.json)). For a formal run, follow the selected
track's JSON configuration. The evaluator reads the entries, seeds, and step limits
automatically. Leave `--entry`, `--seeds`, and `--max-steps` unset for a full run.

Run the examples from the repository root in the platform's simulator environment.
For Instruct and Imitate, start your policy server as in Section 4 and set
`XSTEER_OUTPUT` to your output directory. The examples assume a server on `127.0.0.1:8000`.

### Instruct and Standard

[Instruct](specs/instruct.md) gives the policy a task through `obs["instruction"]`.
Run the same policy on `standard` to compare each variant with its original task.
Use the same system name and different run IDs.

```bash
python scripts/evaluate.py --platform robocasa365 --suite instruct \
  --s1 127.0.0.1:8000 --system my-policy --run-id rc-instruct
python scripts/evaluate.py --platform robocasa365 --suite standard \
  --s1 127.0.0.1:8000 --system my-policy --run-id rc-standard
python scripts/report.py --platform robocasa365 --suite instruct rc-instruct \
  --standard rc-standard --csv comparison.csv
```

The report compares success rates by task. For each split, it gives the mean difference
across matched tasks and a 95% bootstrap interval. Omit `--standard` and `--csv` to
report Instruct alone.

### Imitate with robot or human demonstrations

Use `--suite imitate` for robot demonstrations or `--suite imitate_human` for human-hand
demonstrations. In the **model environment**, install the asset loader with
`python -m pip install -e ".[assets]"`. In your adapter, resolve the video URI and
pass the decoded frames to your model. Cache the frames for the episode.

```python
from xsteer.assets import resolve

# Inside act(obs), when loading the demonstration for an episode
if obs["demo"] is not None:
    video_path = resolve(obs["demo"]["uri"])
```

Videos download from [Hugging Face](https://huggingface.co/datasets/COCOMatrix/XSteer)
on first use. For offline runs, set `XSTEER_ASSETS_DIR` in the model environment to
the root of a local dataset copy. See the [Imitate spec](specs/imitate.md) for demo sources.

In the **simulator environment**, run both variants with a video-conditioned policy.
Each report uses the same suite name and run ID as its evaluation.

```bash
for suite in imitate imitate_human; do
  python scripts/evaluate.py --platform robocasa365 --suite "$suite" \
    --s1 127.0.0.1:8000 --run-id "rc-$suite"
  python scripts/report.py --platform robocasa365 --suite "$suite" "rc-$suite"
done
```

For both Instruct and Imitate, `report.py` shows episode coverage and success rates
with Wilson 95% intervals by system and split.

### Iterate

The `iterate` track on RoboTwin and RoboCasa365 uses a dedicated runner. It compares
retries with different access to the first attempt while keeping model weights fixed.
List the available instances before choosing one.

```bash
python scripts/iterate.py --list
```

For the reference agent, follow the [Iterate setup](specs/iterate.md#running) to install
the pinned Codex CLI and obtain the [evaluator inputs](specs/iterate.md#inputs) from the
maintainers. With the inputs in `iterate-inputs/`, check the starting state and run
the paired retries for one RoboTwin instance.

```bash
python scripts/iterate.py --instance RT-E-G__100 --inputs iterate-inputs --check-reset
python scripts/iterate.py --instance RT-E-G__100 --inputs iterate-inputs --mode paired
```

The runner writes to `iterate-runs/` by default. See the [Iterate metrics](specs/iterate.md#metrics)
for scoring and [XSteer Learn](../learn/docs/iterate.md) for learned policies.

### Building suites (maintainers only)

Evaluation uses the checked-in JSON directly. To freeze a new track, use
[`build_suite.py`](../scripts/build_suite.py) with `--platform <platform>` and
`--track instruct` or `--track standard`. For video tracks, use
[`build_imitate_suite.py`](../scripts/build_imitate_suite.py) with `--track imitate`
or `--track imitate_human` and the corresponding demo sources. Existing frozen tracks
cannot be overwritten.

## 6. Results

`scripts/evaluate.py` writes results under `$XSTEER_OUTPUT/runs/<run_id>/`:

| File | Contents |
|---|---|
| `results.jsonl` | One `EpisodeResult` per episode: entry, seed, success, `progress`, model (policy name and checkpoint), call counts, timing, git commit |
| `errors.jsonl` | Episodes that raised errors: entry, seed, error and traceback. Not counted as results; retried on rerun |
| `rubric/<entry>__<seed>.json` | Raw scoring and step count returned by the platform |
| `videos/<entry>__<seed>.mp4` | Only with `--video` |
| `commands/<entry>__<seed>.json` | Log of commands sent by S2 (empty for end-to-end policies) |
| `config.json` | Command-line arguments, system name and `settings` of the first run (checked on resume) |
| `invocations.jsonl` | One line per launch: time, arguments, git commit |

`success` is authoritative. `progress` is the fraction of boolean checks in the scoring rubric that hold (excluding `success`) and is for reference only; structured scoring such as lists and dicts is not counted.

**Timing** is in `cost`: `wall_s` is the whole episode; `s1_act_s`, `s1_observe_s` and `s2_plan_s` are the cumulative time the eval loop waits on the model (inference plus transport); divide by `s1_calls` and `s2_calls` for the per-call average.

**Resuming**: the same `--run-id` skips (entry, seed) pairs that already have results; entries and seeds can be added. If the model (policy name, checkpoint, `deploy.yml` config), suite content, `--max-steps` or S2 settings differ from existing results, the run is refused and you need a different `--run-id`. Old results without recorded `settings` cannot be resumed either.

**Errors**: when a single episode errors, it is logged to `errors.jsonl` and the run continues with the next one. If the model server cannot be reached or the run is interrupted manually, the whole evaluation stops.

**Exit codes**: 0 means everything has results; 1 means some episode errored or the evaluation was interrupted; 2 means invalid arguments, or the run does not match existing results.

## 7. Baseline policies

Baseline models live in [`learn/policies/`](../learn/policies/README.md): VPP2 (RoboDojo) and LeRobot-format π0.5 (LIBERO, RoboTwin, RoboCasa365), with their weights, environments and launch commands. Serve them by name:

```bash
python scripts/serve_policy.py --policy vpp2 --port 8000
```

## 8. Common pitfalls

- **Isaac exit codes**: closing the app makes the process exit with 0, so after writing results `evaluate` does not close the app and exits directly with the real exit code.
- **RoboDojo assets**: before running Standard or native tasks with multiple seeds, fetch the official `Eval_Layout` at the pinned version per `platforms/robodojo/env/README.md`.
- **Editing `platforms/robodojo/adapter.py`**: the `VALIDATION.json` of the 8 Motion tasks records its sha256; update it after changes.

## 9. Tests

`tests/test_policy_eval.py` covers the following, without a simulator:
- validation of actions and observations;
- enforcement of the declared action type;
- each observation delivered exactly once under `observe_every_step`;
- ending episodes at the platform's own step limit;
- sending S2 commands and slot checks;
- the server protocol;
- `evaluate` output and resuming;
- video tiling;
- each platform's `policy_io` observation and action conversion, extra fields, per-step scoring;
- disabling the websocket heartbeat.
