# Interface Conventions (INTERFACE_VERSION 0.7)

All platforms, tracks and models integrate according to these conventions. **Any change to this document or to `xsteer/schema/` counts as an interface change**:
- it needs core-team review;
- `INTERFACE_VERSION` in `xsteer/conventions.py` must be bumped (it is written into every suite, annotation and result file);
- everyone must be notified in the group chat.

## 1. Unified conventions (code: `xsteer/conventions.py`)

| Item | Convention |
|---|---|
| Units | meters, radians, seconds |
| Pose | position xyz + quaternion **wxyz** |
| Camera extrinsics | `T_world_cam` (camera → world, 4×4), **OpenCV axes**: x right, y down, z forward |
| Pixel coordinates | (u, v), origin at top-left, u to the right, v downward |
| End-effector pose | Always the **TCP**, not the flange. Per-platform offsets are handled in the adapter (e.g., RoboDojo's +0.145 m) |
| Arm naming | `left` / `right`; a single arm is called `main` |
| Gripper opening | Normalized to [0, 1], 1 = fully open |
| Text coordinates (L-coord) | During training, `format_lcoord` normalizes pixel coordinates by `W-1` and `H-1` and takes integers in [0, 255] |
| Canvas style | g1: red box, green line, yellow point, red contact star. Drawn only by `xsteer/primitives/canvas.py`, the same code in training and evaluation |
| Bandwidth | At most 9 points per line (8 waypoints plus the endpoint); the query interval is converted to steps per platform, written in the evaluation config, and is the same for all systems |

## 2. Platform adapter layer (code: `xsteer/platform.py`)

Each platform implements `PlatformAdapter`:

| Method | Purpose |
|---|---|
| `reset(entry, seed)` | Constructs the task from `entry.task` and `entry.task_kwargs`, builds the scene from the seed, and returns the first policy observation |
| `step(action)` | Executes an action (or action chunk) and returns the next policy observation |
| `noop_action()` | Returns an action that keeps the robot in place |
| `frame()` | Returns the current RGB frame of the main camera, shape H×W×3, type `uint8` |
| `privileged_state()` | Simulation ground truth, converted to the conventions above: per-arm TCP pose, gripper, cameras, object poses |
| `check_success(entry)` | By default calls the task's own success check. If `entry.success_predicate` is set, calls the function registered in `predicates.py`. Returns `{"success": bool, "rubric": {...}}` |
| `replay(episode_id)` | Replays a training episode for annotation; platforms that cannot replay raise `NotImplementedError` |
| `get_state()` | Returns a simulation snapshot in a platform-defined format, used by Iterate's paired resets and by `check_task`. Raises `NotImplementedError` by default |
| `set_state(state)` | Restores a simulation snapshot, keeping the task and parameters selected by the most recent `reset`. Raises `NotImplementedError` by default |
| `state_for_comparison(state)` | Extracts the snapshot shared by counterfactual tasks. Keeps the full physical state. Returns the original snapshot by default |
| `success_window_steps` | Upper bound on the number of noops needed to cover the success check window. Default 0 |
| `success_window_elapsed(noop_steps)` | Decides whether the noops since reset cover the check window. By default compares against the upper bound |
| `reset_objects()` | Required for platforms that use `check_task`. After settling, returns a `ResetObject` for each movable task object, containing workspace support, linear velocity (m/s) and angular velocity (rad/s) |
| `reset_issues()` | Optional. Reads the settled scene and returns one diagnostic string per issue. Returns an empty list by default |
| `close()` | Platforms that provide this method can explicitly release simulator and rendering resources |

`Capabilities` must be declared truthfully: whether replay is possible, the object-side ground-truth tier (`gt / near_gt / approx / none`), whether there is an expert, arms and cameras.

**Policy observations** may contain only what a policy could normally obtain (camera RGB, proprioception) and must not carry privileged information.

## 3. Test entry format (code: `xsteer/schema/suite.py`)

A suite is a list of `SuiteEntry`. `suites/<platform>/dev.json` is one `Suite`; the release file `suites/<platform>/v1.0.json` holds one entry list per track (`instruct`, `standard`, `imitate`, `imitate_human`, `iterate`), each loaded as a `Suite` whose `suite_version` is `v1.0`, `v1.0-standard`, `v1.0-imitate`, ...:

| Field | Description |
|---|---|
| `entry_id` | Globally unique |
| `track` / `split` | Track and split (enums in code) |
| `base_task` | Standard mother task; Novel entries use the official task name |
| `task` | Name of the environment to construct; can be an official task name or a task name registered by the platform |
| `task_kwargs` | Keyword arguments passed to the task constructor; defaults to an empty dict |
| `factor` / `factor_tags` | Which single factor changed relative to the mother task; left empty for Standard and Novel |
| `seeds` | Test seeds; must not overlap with the seeds used to select tasks |
| `counterfactual_group` | Entries in the same group with the same seed form one pair-solved unit |
| `success_predicate` | Optional scoring predicate name. When omitted or `null`, the task's own success check is used |
| `reference_plan` | Reference plan: subtasks, target ids, regions, predicates |
| `demo` | Required for Imitate: demo address, source (`self / cross / human`), source seed |
| `iterate` | Required for Iterate: max attempts and protocol (`reset / continue`) |
| `novel_audit` | Required for Novel: tier, nearest seen task, kNN probe score, whether solvability was verified |
| `heldout_tasks` | Tasks that must never appear in training data |
| `acceptance` | `candidate` (submitted by the platform, default) or `accepted` (passed acceptance on main: `check_task` passes for all registered seeds, and the instruction has been manually checked against the review image). Only main can change it to `accepted`; frozen suites include only `accepted` entries |

**Validation rules** (written in the schema; violations raise an error immediately):
- the split must belong to the corresponding track;
- except for Standard and Novel, steering splits must state which factor changed;
- Imitate must provide a demo, Iterate must provide an iterate config, Novel must provide a leakage audit;
- the demo must not come from a test seed;
- the same `counterfactual_group` has at least 2 entries, with the same seeds.

**Leakage check**: every training data loader must call `xsteer.schema.assert_no_leakage(train_task_ids, heldout)`. `heldout` can be a `Suite` or a set of held-out task names. Annotation scripts use `HELDOUT_TASKS` in `platforms/<platform>/annotation.py`.

### 3.1 Variant contract (code: `xsteer/suite_builder.py`, example: `platforms/_template/`)

| Location | Requirement |
|---|---|
| `platforms/<platform>/variants/<track>/<split>.py` | Exports `build() -> list[SuiteEntry]`; files whose names start with `_` are not collected |
| `platforms/<platform>/predicates.py` | `PREDICATES: dict[str, (PrivilegedState, SuiteEntry) -> bool]`. Every step predicate of the reference plan and every `success_predicate` explicitly specified by an entry must be registered here |
| `platforms/<platform>/tasks/` | Registers new tasks outside the upstream package; task subclasses implement the success check. `__init__.py` imports these tasks and exports `SOLVERS` keyed by task name; each solver takes `(adapter, entry)` |
| `scripts/build_suite.py --platform <platform>` | Collects all variants and writes `suites/<platform>/dev.json` |
| `scripts/check_task.py --platform <platform>` | Checks entries with a registered solver and outputs `summary.json` and `review.jpg` |

`check_task` instantiates, without arguments, the single `PlatformAdapter` subclass defined in `adapter.py`. By default it uses all suite seeds of the entry and 10 noop steps. Use `--entry ID ...` to select entries, `--seeds N` to take the first N seeds of each entry, and `--noop-steps N` to set the number of steps. After solving, each selected entry is compared with the other entries in its group, including unselected entries. The review image depends on Pillow, which can be installed with `pip install -e ".[annotation]"`.

### 3.2 Freezing
- `dev.json` can be regenerated at any time and is used for development and pilots.
- A release track is frozen into `suites/<platform>/v1.0.json` with `scripts/build_suite.py --track instruct|standard` (Imitate: `scripts/build_imitate_suite.py --track imitate|imitate_human`). After freezing, tag `suite-v1.0` on main; everything at this commit (suites, `docs/specs/`, code) counts as frozen.
- After freezing, nothing is modified; the builders refuse to replace a frozen track. Any change means a new release.

## 4. Training annotation format (code: `xsteer/schema/annotation.py`)

The g1 training annotations are released on Hugging Face ([COCOMatrix/XSteer](https://huggingface.co/datasets/COCOMatrix/XSteer)); the dataset card documents every file. The parts that belong to the interface:

- One `EpisodeAnnotation` (JSON) per episode: events (grasp / release, etc.), subtask segments, cameras, object-side ground-truth tier.
- **Annotations are drawn on the first frame of each subtask**, projected with the camera pose of the `start` frame. Each subtask has `steer.json`, `overlay.jpg` and three command files `C_target`, `C_full`, `L_rich`.
- Each command file sets `bc_condition_mask` according to its own content; it is `true` when there is a command. During training, control samples are filtered by the primitive status in `steer.json`, and text coordinates (`xsteer/primitives/lcoord.py`) are generated with the same primitive sampling as the canvas condition.
- Each `EpisodeAnnotation` records the `git_commit` and `interface_version` that produced it, and each `steer.json` records the rule version and profile.

## 5. S1↔S2 commands (code: `xsteer/schema/command.py`)

`SteerCommand` has three optional slots; at least one must be present:

| Slot | Content |
|---|---|
| `text` | `level`: task / subtask / atomic; `form`: natural / lcoord |
| `canvas` | The g1 elements of one subtask on the specified camera. All four fields are optional, at least one must be given: `box` (the object to manipulate, `x0, y0, x1, y1`), `point` (where to put the object), `trace` (a list of 1–2 gripper paths, each with 2 to 9 points), `contact` (1–2 contact points, one per acting hand, where the hand grasps or touches the object; from profile v7). Coordinates are `x/(W-1)`, `y/(H-1)`, ranging from 0 to 1 |
| `reference` | goal image, demo clip. The goal image can be given directly as image bytes `goal_image` (encoded PNG or JPEG), so S1 and S2 need not share a filesystem; the bytes are not written into the command JSON and are not sent back to S2 with the history. The evaluation saves them separately as `commands/<entry>__<seed>/<step>_goal.<png|jpg>`, and the command record's `reference.goal_image_file` points to it |

- The canvas has no arm, primitive type, label or mask fields, because g1 does not draw them. The grasp location is where the line intersects the box, and the acting arm is the gripper at the start of the line.
- The canvas is drawn by `xsteer.primitives.canvas.canvas_jpeg` onto the frame at `SteerCommand.t` and encoded as a quality-92 JPEG before being handed to S1, matching `overlay.jpg` from training. Each element is also drawn separately (`element_jpegs`, same frame, same drawing style) for S1s that receive annotation images per element. The schema only checks the structure of the canvas; it does not check canvases from S2 against the g1 rules.
- Each S1 declares which slots it accepts via `S1Capabilities`; the evaluation loop checks this, and S2 cannot send slots that S1 has not declared.
- Query timing: `start / interval / release / request / timeout`, one fixed set per platform, the same for all systems.
- In the Instruct track, the reference slot can only be retrieved by S2 from training data or generated by S2 itself; user-provided demos always go through the Imitate track.

## 6. Policy evaluation interface (code: `xsteer/interface/policy_eval.py`, `xsteer/serving/`)

N policies and M platforms each write one adapter (N + M) instead of pairwise integration (N × M).

```
adapter.reset/step --policy_io--> standard observation --> S1 / S2 (same process or policy server)
adapter.step <--policy_io-- standard action <--
```

### 6.1 Platform side

Each platform defines a `PolicyIO` subclass in `platforms/<p>/policy_io.py` that wraps the platform's `PlatformAdapter`. Reset, step and scoring all go through the adapter; `PolicyIO` only converts observations and actions. The evaluation loads it automatically by platform name. Currently available for RoboDojo, RoboTwin, LIBERO, RoboCasa365 and RoboCasa GR1.

| Item | Purpose |
|---|---|
| `embodiment` | `Embodiment`: per-arm `arm_dof` / `ee_dof`, standard camera name → native camera name, supported action types, control frequency, `ee_frame` (what `<arm>_ee_pose` means on this platform); optional `extra_state` / `extra_action` (field name → dimension) for platform-specific sensors and commands, e.g., RoboCasa365's mobile base |
| `standard_observation(obs)` | Converts the observation returned by reset/step into `{"images": ..., "state": ...}` |
| `action_from_standard(action)` | Converts a validated standard action into the array accepted by `adapter.step()` |
| `use_action_type(kind)` | Before reset, switches the adapter's control mode according to the action type declared by S1. RoboDojo's adapter has `control_mode` (`joint` / `ee`) |
| `episode_over()` | True when the platform ends the episode itself (native step limit or success). When present, `max_steps` can be omitted and the platform's native limit is used |
| `success_every_step` | When true, the loop scores after every step and stops on success; by default it scores once per action chunk. Used for platforms that do not end the episode themselves after success (LIBERO, RoboCasa365, GR1), so that the action chunk length does not affect whether success is counted |

### 6.2 Standard observation

| Field | Content |
|---|---|
| `format` | `"xsteer-obs/1"` |
| `platform` / `step` | Platform name; number of control steps executed since reset |
| `instruction` | The text S1 should follow: the command content when there is an S2 text command, otherwise the entry's `instruction`; if the entry has none, the simulator's built-in instruction |
| `images` | Standard camera name → H×W×3 `uint8` RGB |
| `state` | `<arm>_joint_pos`, `<arm>_gripper`, optional `<arm>_ee_pose` (xyz + wxyz, meaning given by `ee_frame`), and the `extra_state` fields declared by the platform |
| `steer` | The latest `SteerCommand` (dict), or `null` if none. A canvas comes with `image_jpeg`: the view of that camera when the command was issued, drawn by `canvas_jpeg`, matching `overlay.jpg` from training; and `element_jpegs`: `{element: JPEG}`, one image per element. When S2 gave goal image bytes, `reference` comes with `goal_image` |
| `demo` | The demonstration of an Imitate entry (`DemoRef`: `uri`, `source`, `source_seed`), given unchanged at every step; `null` for other tracks |

`<arm>_` is `left_` / `right_`; a single arm (`main`) has no prefix. Observations contain only sensors a real policy could access; `build_observation` rejects other state keys. Entry id, split and object poses are not given.

### 6.3 Standard action

One dict per control step; the model returns one action chunk (list) at a time. Each action must cover all arms and use only one type:

| Type | Keys |
|---|---|
| `joint` | `<arm>_joint_pos` (arm_dof, absolute target) + `<arm>_gripper` |
| `ee` | `<arm>_ee_pose` (7, absolute target, same meaning as `<arm>_ee_pose` in the observation, handed to the platform's own IK) + `<arm>_gripper` |
| `delta_ee` | `<arm>_delta_pose` (6, base frame dxyz + axis-angle) + `<arm>_gripper` |

The `extra_action` fields declared by the platform can be attached to any type and are all optional: when not sent, that part of the robot stays still.

A 1-DoF gripper takes an opening in [0, 1], 1 = fully open. `validate_action` checks keys, dimensions, finite values and the opening range.

### 6.4 Policy side

Each policy is a directory containing the two files below. This repo contains only the template `policies/demo/`; baseline models live under `policies/` in xsteer_learn. During evaluation, `--policy` takes the directory path:

| File | Purpose |
|---|---|
| `model.py` | Defines `Model`; S1 inherits from `PolicyModel`, S2 inherits from `PlannerModel` |
| `deploy.yml` | Passed as a dict to `Model(config)`; can be overridden at startup with `--set key=value` |

| Method | Contract |
|---|---|
| `PolicyModel.capabilities` | `S1Capabilities`; by default accepts only task-level text. The evaluation loop refuses to send undeclared slots |
| `PolicyModel.reset(seed=None)` | Clears in-episode state. `seed` is this episode's seed; models that sample use it to reset their RNG. Models written as `reset(self)` do not receive it and still work |
| `PolicyModel.act(obs)` | Returns an action chunk |
| `PolicyModel.action_type` | The action type the model outputs (`joint` / `ee` / `delta_ee`); one model uses only one |
| `PolicyModel.observe_every_step` / `observe(obs)` | Set to true for models that maintain their own observation history (e.g., VPP2): for each step executed within an action chunk, the loop passes the new observation to `observe`; the observation at the last step of the chunk goes to the next `act`, so each observation reaches the model only once |
| `PlannerModel.reset(task_context)` | For Instruct, `task_context` is `{"instruction", "platform"}`; for native tasks, `instruction` is the simulator's built-in instruction. Imitate additionally adds `demo` (same as `demo` in the observation) |
| `PlannerModel.plan(obs, history)` | Returns a `SteerCommand` dict; `t` must equal `obs["step"]` |

A model's training code and dependencies stay in its own repo or environment; it only needs to `pip install` this repo.

### 6.5 Serving protocol `xsteer-serve/1`

- websocket + msgpack (numpy arrays keep dtype and shape); requires `pip install -e ".[serve]"`.
- After connecting, the server first sends `{"protocol", "interface_version", "model": describe()}`, and the client checks the protocol and `INTERFACE_VERSION`.
- Request `{"id", "method", "payload"}`, response `{"id", "ok", "result" | "error"}`. Only `describe / reset / act / observe / plan` are exposed. When the model raises an error, the connection is not dropped; the full traceback is in the server log.
- The port is opened only after the model has loaded; the client keeps reconnecting for 15 minutes to cover cold starts. One server process serves only one evaluation at a time.

### 6.6 Evaluation loop

`run_episode(adapter, entry, seed, s1, config, s2=None)`:
1. reset the platform, S1 and S2;
2. S2 plans at the start and every `s2_interval` steps, only between two action chunks;
3. no interruption until the action chunk finishes, `max_steps` is reached or the platform ends the episode; success is checked after each chunk, and the loop stops on success;
4. returns success, rubric, number of steps, the list of commands and the number of calls. `to_result` converts it to `EpisodeResult`.

```bash
python scripts/serve_policy.py --policy <name> --port 8000                 # model environment
python scripts/evaluate.py --platform robodojo --s1 <host>:8000 --max-steps 600   # simulation environment
python scripts/evaluate.py --platform robodojo --s1-policy demo --max-steps 50 --seeds 1 --entry <ID>
python scripts/evaluate.py --platform robodojo --s1 <host>:8000 --native-task <TASK> --seeds 10   # native task, aligned with the policy's published results
```

`describe()` additionally reports `identity`: policy name, checkpoint and config (with key-like entries removed), written into the result's `models` and `config.json`.

Results are written to `$XSTEER_OUTPUT/runs/<run_id>/`: `results.jsonl`, `errors.jsonl`, `rubric/` and `commands/<entry>__<seed>.json`, `config.json`, `invocations.jsonl`. Rerunning with the same `--run-id` skips existing results; it refuses if settings such as model, suite or step count differ. An error in a single episode is recorded in `errors.jsonl` and the run continues; a dropped connection stops the run. `max_steps` and the query interval are set per platform and are the same for all systems.

## 7. End-to-end frontier models (code: `xsteer/agents/`)

The interface follows the agent protocol of the LEAF benchmark (lffbench, MIT): MCP tools + `move_eef`.

- **How it runs**: the model API can be called directly, or the model can run inside Claude Code or Codex (`cli_harness.py`, `scripts/e2e_run.py`; subscription or API authentication both work). When running in a CLI:
  - only the benchmark's three MCP tools are exposed (`scripts/e2e_mcp_server.py`); the CLI's built-in tools, user config, memory, skills and plugins are disabled; Codex uniformly uses LEAF's generic model catalog (plain function tools, no code mode and no multi-agent tools);
  - each run uses a throwaway HOME / config directory and an empty working directory, with an environment variable allowlist;
  - CLI version, authentication method, model, reasoning effort, tokens and cost are recorded (`harness.json`). Results are labeled separately as "API / Claude Code / Codex".
  - Datasets (following LEAF's `lerobot_replay.py` / `lerobot_export.py`): `scripts/e2e_replay_commands.py check|record` replays from the command log on the same code (skipped if motion-related code has changed since that run), checking each reply and the final outcome one by one. In record mode it records observations per frame (three cameras, joints, end-effector pose, measured gripper) and the platform's native actions (RoboTwin 14-dim qpos, with one frame taken every 25 physics steps; RoboDojo 16-dim ee, 25 Hz) and annotations; `scripts/e2e_lerobot_export.py` packages consistent episodes into LeRobot v3.0 (one dataset per platform, run in `<workspace>/envs/lerobot`).
  - Batching: `scripts/e2e_batch.py` (system × entry × seed, one process per episode, parallelizable and resumable, one run directory per system); reporting: `scripts/e2e_report.py` (success rate with Wilson intervals, pair-solved, one-sided success share, progress, cost, termination mode, `move_eef` diagnostics). The robot server writes `<entry>__<seed>.outcome.json` next to the command log (termination reason, rubric, budget used, obstacle contact summary). On platforms with obstacles (RoboTwin Motion), PolicyIO `obstacle_contacts()` records at every physics step which parts touched an obstacle, and `body_part()` classifies them into gripper end (link6–8, wrist camera), arm (link1–5) and object; each command's contacts are written into the `obstacle_contacts` field of the command log and **are not told to the model**. The report splits collisions into "gripper end touched first" (controllable by the model) and "only the arm touched" (determined by IK).
  - `cost` in `results.jsonl` is written only after the CLI exits: the robot server, with `--defer-result`, first writes the result row into the episode directory, and `e2e_run.py` appends it after filling in the model's cost. `calls` = number of model turns (Claude Code's `num_turns`; for Codex, the number of tool calls); `input_tokens` includes cache reads and writes; Codex does not report dollars, so `usd` is recorded as 0; `wall_s` is the duration of the episode itself. The number of robot commands is in the command log.
- **Tools** (`e2e_tools.py`; the total number of tool calls per episode is capped, by default at 2.5 times the robot command cap):
  - `robot`: one robot command (`status`, `observe`, `move_eef`, `finish`; embodiments that can move also have `torso` and `move_base`, see below);
  - `shell`: runs bash in the agent's working directory; no network, cannot see the repo, data, credentials or other runs, 60 s timeout, python3 with numpy / scipy / Pillow;
  - `view_images`: views images in the working directory, at most 8 at a time.
- **Instruction**: by default the suite entry's `instruction`; if the platform adapter provides `episode_instruction` (a more specific sentence for this episode), the README uses it. Currently only RoboCasa365 does: Composition states the positions of the target cabinet and drawer for this episode's scene, and Novel uses the simulator's per-seed original sentence with the scoring requirement added (`platforms/robocasa365/wording.py`).
- **Observation**: the same camera RGB as the policy. The reply to each robot command gives the end-effector grasp point position (m), orientation (by default with directional semantics: `ee_approach` the gripper pointing direction and `ee_closing` the direction in which the two fingers close, unit vectors in the world frame; for ablations it can be switched to roll/pitch/yaw or quaternion wxyz, see `xsteer/agents/orientation.py`), the measured gripper opening (PolicyIO's `measured_gripper()`, 0 = closed with empty hand, stays above 0 when holding an object; the gripper value in the platform observation is the command: RoboTwin reports the drive target, RoboDojo reports the command after one has been sent), joint angles, and the remaining budget. The remaining budget is placed in the first field `budget` of every reply (e.g., "312 of 900 motion steps left (35%, 15.6 s); 41 of 80 robot commands left"), and when any budget is ≤ 25% a `budget_warning` is added (stating that one `move_eef` uses at most the number of steps corresponding to the timeout, even if it does not reach the target); the README states that the motion budget usually runs out first. Models often do not track motion steps and get cut off by the budget halfway through a slow attempt; this should not count as a model capability issue, so the budget must be prominent; the `budget_left` field is kept. `move_eef` additionally gives the distance from the commanded target when it stopped (cm, degrees); this is control tracking error, not task progress. Task progress or success is not reported; no depth, segmentation, object poses or camera parameters are given.
- **Action**: `move_eef` gives an absolute target for the grasp point (x, y, z; orientation is written by default as `approach=x,y,z closing=x,y,z`, and keywords such as `down`, `+x` are also accepted; the two must be roughly perpendicular (angle ≥ 60°) and are orthogonalized by the harness; when only approach is given, the closing direction follows with minimal rotation; closing is equivalent to its opposite, and the one with the smaller rotation is taken; with `--orientation rpy|quat` it becomes roll/pitch/yaw or qw/qx/qy/qz; gripper; dual-arm platforms write `arm=`). It is executed in closed loop by the platform's own IK / OSC (the gripper keeps moving until the measured opening stops changing), and returns once the error is ≤ 5 mm / 3° and motion has settled, or on timeout (at most 4 s); displacement per command ≤ 0.10 m; motion planning with collision checking is not allowed. When the platform's `ee_pose` is not the grasp point, PolicyIO declares the offset with `tcp_offset` (RoboDojo: flange along x 0.145 m; RoboTwin: link6 along x 0.12 m), and declares with `gripper_axes` the directions of the gripper's approach axis and closing axis in the ee frame (RoboDojo, RoboTwin are x and y, from the finger joints in the URDF; the Panda in RoboCasa365 and LIBERO is z and y, measured in simulation). `finish` ends the episode; success is determined by the simulation predicate.
- **Platforms that reach the target in one step** (PolicyIO `steps_reach_target`, currently RoboTwin): one platform step is itself a motion to the target (RoboTwin's `take_action`: TOPP timing, executed at 250 Hz), with no fixed control frequency. `move_eef` takes at most `reach_attempts` (3) steps, stops once at the target, and does not accept `duration`; the motion budget is counted in steps. RoboTwin's upstream `ee` action uses planning with collision checking and cannot be used; PolicyIO does its own pure kinematic IK (SAPIEN's Pinocchio model, freeing only the 6 joints of the commanded arm), solving every 1 cm / 5° along the straight line from the current pose to the target, and stops at the farthest segment within joint limits and without jumps; when the straight line leaves the reachable range, the reply gives `reach_limit`.
- **Embodiments that can move** (PolicyIO provides three hooks `mobility_limits` / `mobility_state` / `with_mobility`, currently RoboCasa365's PandaOmron; can be turned off with `E2EConfig.mobility=False`): `torso height=..` (raise/lower the torso to an absolute height, 0–0.34 m) and `move_base [forward=..] [left=..] [turn=..]` (relative to the current base pose, meters / degrees, counterclockwise positive, translation and rotation simultaneously; ≤ 1 m / 90° per command), both closed-loop on the measured base pose and torso height (base 1 cm / 1°, torso 3 mm), with the arm held still in the base frame; it stops if it gets no closer to the target than 1 cm and 1° within 1 s, and reports `blocked` if still far from the target; the reply gives how far it moved and why it stopped. Between commands, the harness holds the base pose and torso height in closed loop (the native controller uses the current position as reference at each step, and when given 0 the torso sinks under arm load). Each reply also gives `base`: x / y / yaw relative to the episode start and the torso height (official data also includes the base pose, so it is not privileged information). This is not part of the standard action, and policy evaluation is unaffected; base and torso motion also consume control steps, and each counts as one robot command.
- **Success check**: the harness calls `adapter.check_success` after every control step and records the step of the first success, but does not end the episode; the episode ends only on `finish` or when the budget runs out, so the model cannot infer success from an early end of the episode. For platforms whose success check requires the scene to rest for a while (RoboTwin's Motion and Composition variants: 125 physics steps after release), at the end of the episode the harness first holds in place for PolicyIO `settle_steps_after_finish` steps (RoboTwin: 3 steps, i.e., 150 physics steps) before checking; these steps do not count toward the model's budget. The result counts "succeeded at some point or successful at finish", consistent with the stop-on-success convention of policy evaluation; the rubric also records `success_at_finish` and `first_success_step`. For platforms that themselves end or freeze the episode on success (RoboDojo's `end_flag`, RoboTwin's `eval_success`), PolicyIO provides `continue_after_success()`, and the harness executes every step inside it; policy evaluation does not use this hook.
- **Attempts**: currently one per episode; multiple attempts for Iterate will be integrated later.
- **Budget**: simulation is paused during inference. When the platform provides a native step limit (PolicyIO `native_step_limit`), the budget is scaled per task: control steps = `motion_scale` × native limit (`e2e_run.py` default 2), robot commands = native limit / 10, clamped to 40–200; without a native limit, the default is 80 commands. Native limits: RoboDojo uses the task's `step_lim`; RoboCasa365 uses the mother task's official evaluation horizon in `robocasa.utils.dataset_registry` (Composition further multiplied by the number of subtasks in the plan); LIBERO / LIBERO use the standard LIBERO evaluation limit of the suite the mother task belongs to (spatial 220, object 280, goal 300, 10 520). The budget actually used is written into the episode record.
- **Invalid episodes**: episodes in which the CLI stopped due to a model API error (subscription quota exhausted, overload, network; Claude Code's `is_error`, Codex's `error` / `turn.failed`) and the model did not `finish` have their result row written to `invalid.jsonl` instead of `results.jsonl`: they are not in the report's denominator and are rerun when the batch resumes.
- **Forbidden**: privileged state, per-task notes or demonstrations, cross-trial memory, per-task prompt tuning.

## 8. Result format (code: `xsteer/schema/result.py`)

- One `EpisodeResult` line per episode (JSON lines):
  - suite version, entry, seed;
  - the system under evaluation;
  - success, rubric progress, number of attempts;
  - command log address;
  - model (policy name, checkpoint);
  - cost (number of calls, tokens, dollars, whole-episode time, model time);
  - git commit.
- Result files go on shared storage, not into git.

## 9. Shared storage (code: `xsteer/paths.py`)

| Path | Content |
|---|---|
| `$XSTEER_DATA/<platform>/raw/` | Raw training data (read-only) |
| `$XSTEER_DATA/<platform>/demos/` | Test demos for the Imitate track |
| `$XSTEER_OUTPUT/runs/<run_id>/` | `results.jsonl`, command logs, config snapshot |
| `$XSTEER_OUTPUT/check_task/<platform>/` | Task acceptance reports and review images. Use `--output DIR` to specify another directory |

Code reads shared storage paths through `xsteer.paths`.

Released Imitate suites reference demos by `hf://` URIs (e.g., `hf://datasets/COCOMatrix/XSteer/imitate/eval/<platform>/{robot,human/L0}/<entry_id>.mp4`), resolved to a local path with `xsteer.assets.resolve(uri)` (`xsteer/assets.py`). `python -m xsteer.assets <suite.json>` prefetches a suite's demos; `XSTEER_ASSETS_DIR` points to a local mirror of the dataset repo, and `XSTEER_ASSETS_REVISION` pins a revision. See [Imitate](imitate.md).
