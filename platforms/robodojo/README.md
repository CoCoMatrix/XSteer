# RoboDojo (bimanual ARX X5)

**Bimanual** (done alongside RoboTwin 2.0, for comparison with each other)

- **Upstream**: RoboDojo (2607.04434), Isaac Sim 5.1 (pinned version, see `env/`)
- **Training data**: official 34 tasks × 100 episodes + DLC 100 episodes (about half teleoperated)
- **Ground truth**: **cannot be replayed** (official training layouts are not public yet, issue #12 / #40 / #36)
  - Robot side: ground truth (EE, gripper and per-frame camera intrinsics/extrinsics are all in the HDF5)
  - Object side: near ground truth or approximate. ① Pose estimation from known meshes + the depth version of the data; ② object position inferred from the TCP position at grasp time (measured median errors 0.7 cm / 2.3 cm), then masks filled in with SAM point prompts

## Development entry points

- [RoboDojo illustrated task cards](../../docs/task_cards/robodojo.md): 27 confirmed task environments, with scene images, representative instructions, success checks and design rationale.
- [Environment installation and version pinning](env/README.md): upstream source, dependencies, patches, assets and runtime environment.
- [Collaboration and new-task onboarding](CONTRIBUTING.md): directory boundaries, branching, onboarding steps and open items.
- [New-task development workflow](TASK_WORKFLOW.md): six-step workflow, layered verification, first-task retrospective and standard deliverable structure.
- [Task index and doc template](tasks/README.md): unified entry point for subsequent tasks.
- [First semantic sorting task](tasks/docs/classify_objects_semantic/README.md): A/B, temporal checks, pilot layouts and acceptance commands for `classify_objects_semantic`.
- [Fill pen holder by type order](tasks/docs/fill_pen_holder_semantic/README.md): `fill_pen_holder_semantic`; first hold the pen holder, then insert pens one at a time in A/B order, and finally put it back on the table.
- [Hang mugs by instruction](tasks/docs/hang_mugs_semantic/README.md): `hang_mugs_semantic`; replaces one pumpkin mug in place, and hangs mugs one by one stably in two opposite A/B orders on the same layout.
- [Organize the table in semantic order](tasks/docs/organize_table_semantic/README.md): `organize_table_semantic`; four objects referred to by function, opposite A/B orders; in seed 1 the alarm clock is moved 12 cm left to clear the keyboard target area.
- [Pick coins by gold/silver color](tasks/docs/deposit_coin_semantic/README.md): `deposit_coin_semantic`; reuses the original coin geometry and small cradle, adds a silver-material copy, and deposits only the color specified by the instruction.
- [Motion task delivery index](tasks/docs/MOTION_INTEGRATION.md): 8 parent-task subclasses, 9 pilot entries, with per-task fixed layouts, asset lists, physics diagnostics and verification records; reuses the same adapter and checker.

This branch provides a generic task entry point that calls RoboDojo's native loader. Whether a task runs still depends on the native task,
config, layouts and assets; the current control mapping is limited to bimanual ARX X5. Semantic sorting provides a development-time task and acceptance entry point;
for the exact pass scope, see the task verification report; this does not mean the formal benchmark is frozen or policy evaluation is complete.

## Known pitfalls
- **EE is recorded at link6; the TCP is 0.145 m along its +x direction** (`adapter.TCP_OFFSET_LINK6_X_M`); projecting without the offset is off by 50–170 px
- Camera extrinsics are camera→world with OpenGL axes and must be converted to OpenCV (`xsteer.primitives.projection.opengl_to_opencv`)
- Depth exists only in the depth version of the data
- Only kinematic replay is done, not physical open-loop replay (the gripper command is the measured opening, and grip force is close to 0)
- Each of the 8 Open tasks has only one instruction template; issues #51 / #53 / #55 / #56 reported mismatches between instructions and checks, so verify each one before use
- No expert: solvability of new variants is verified with privileged scripts written using the bundled `env/planner_manager/curobo_planner.py`
- For reproducibility issues see issue #84
- There are official checkpoints for 48 policies that can be used directly as baselines

## Native task interface adaptation (2026-11-18, development verification)

`RoboDojoAdapter` takes the native task name given by `entry.task` and runs a single environment with bimanual ARX X5.
It finds the task and YAML via upstream `task_registry.load_task_class` and `task_config_path`,
and still reads `_task.yml` with `process_config`. Own tasks extend the native search path via `tasks.register()`;
`TASKS` only declares the parent-task config mapping; the native loader is not copied.
It uses upstream `EvalEnv.reset` / `take_action` / `ObsManager` and does not reimplement action interpolation.
The in-repo [RoboDojo patch](env/patches/robodojo-interface.patch) must be applied: `create_eval_env(..., model_client=...)`
supports external action calls, and `TiledCaptureManager.reset()` cleans up old rendering resources.
Source baseline `fbfbbcb3801397fa00dcffaef3ca64d97c3fe76f`.

- action: 14-dim absolute targets, `[left_q1..q6, left_open, right_q1..q6, right_open]`.
  Joints are in radians, opening is in [0,1] (1 fully open). 25 Hz; the official interpolation is 10 physics steps of 0.004 s per action.
  Action chunks are not supported yet; invalid dimensions, non-finite values and out-of-range openings are rejected.
- observation: the official `vision/state/instruction/additional_info`, without object ground truth.
  The native `state.*_ee_pose` keeps link6 semantics; only `privileged_state().ee_pose` is converted to TCP.
  The gripper field of the native state is the upstream control record; the privileged gripper uses the measured opening.
- `frame()` returns a copy of the head RGB from the most recent reset/step, without secretly advancing the simulation.
- `privileged_state()`: TCP = link6 + 0.145 m along local x, quaternion wxyz;
  cameras OpenGL→OpenCV, object poses from the simulator. Camera names are the real
  `cam_head/cam_left_wrist/cam_right_wrist`.
- In `reset(entry, seed)`, seed is a **list index** produced by the native SeedManager after sorting the layout files,
  and is not guaranteed to equal the trailing number of the file name; `task_kwargs.layout_set` defaults to 0. Both must be non-negative integers.
  Other kwargs are forwarded to the native task constructor; only parameters explicitly declared in the task's inheritance chain are allowed, rejecting typos that
  `**kwargs` could silently swallow. Changing task / layout_set / constructor parameters closes the old environment and rebuilds it;
  changing only seed or instruction usually reuses the environment; when a task declares `rebuild_on_reset=True`, it is rebuilt every time.
  An externally injected env is not replaced automatically.
- Objects are enumerated from the native `LayoutManager.get_layout_records()`, using their actual labels and reading world coordinates.
  Unlabeled scenery is not used as a reference-plan target; duplicate labels raise an error. Rigid / Articulation read native poses,
  Geometry / Garment read root state, Dynamic reads world pose; Fluid has no unified root pose yet and
  raises an explicit error. The root pose of articulated objects / cloth is not equivalent to the full joint / deformation state, which is not adapted yet.
- The camera list comes from the current native CameraManager; the main view prefers `cam_head`, otherwise the first item of the native list.
  `Capabilities` is maintained separately per adapter and updated after switching tasks.
- rubric keys are `check:<group>:<index>`, computed by the native `check_once`, supporting nested AND/OR.
  The rubric is a snapshot of the main check conditions registered at reset; the final success still comes entirely from the native `get_reward`,
  including its final / trigger / query states; the per-item results of the main check are not treated as the complete success criterion.
- Before grabbing the first frame, it waits for resources to load and warms up at least 32 renders (without advancing physics). Only syncing camera frames
  does not guarantee materials are loaded: an old smoke run captured the placeholder render with a black bowl and gray table, which became a white bowl and wooden table after warm-up.
- success follows the official reward state machine (success can latch); the rubric reports the current state of each check.
  Hand-placed positive/negative examples only verify the predicate mapping, and do not mean a robot completed the task or that physical stacking is stable.
- Own tasks can implement a generic `get_task_success()`, so that the check shares the same logic as their native RewardManager;
  the adapter passes this result through directly, without hard-coding tasks in the public interface.
- The historical scope of the native task verification above does not include training replay, solvers or snapshots.
  The added semantic sorting provides a state-fixture solver, a pilot dev suite, and `get_state/set_state` for rigid-body-only tasks;
  unsupported objects or a missing task state protocol raise explicit errors. There is no robot pick-and-place expert or formally frozen suite yet.

After activating the environment per [env/README.md](env/README.md) and setting `XSTEER_REPO`, `ROBODOJO_REPO` and
`PYTHONPATH`, run from the RoboDojo source root (put the output directory outside the code repo):

```bash
export ROBODOJO_EVIDENCE=/path/to/outputs/stack-bowls-interface
cd "$ROBODOJO_REPO"
python "$XSTEER_REPO/platforms/robodojo/tools/validate_stack_bowls.py" \
  --mode native --output "$ROBODOJO_EVIDENCE/native"
python "$XSTEER_REPO/platforms/robodojo/tools/validate_stack_bowls.py" \
  --mode adapter --repeat-reset --output "$ROBODOJO_EVIDENCE/adapter"
python "$XSTEER_REPO/platforms/robodojo/tools/compare_stack_bowls.py" \
  --native "$ROBODOJO_EVIDENCE/native" \
  --adapter "$ROBODOJO_EVIDENCE/adapter" \
  --output "$ROBODOJO_EVIDENCE/comparison"
```

The second official rigid-body task uses the same script, just adding `--task stack_blocks`; for installing its assets see the env README.
Adding `--switch-task stack_blocks` in adapter mode verifies environment rebuilds for
`stack_bowls → stack_blocks → stack_bowls` within the same application. The original script name is kept for compatibility with old commands;
the bowl-stacking-specific hand-judged fixtures run only with `--task stack_bowls`.

Each run uses a separate process and outputs 75 action steps, 76 state frames, lossless PNGs at three moments, three recorded MP4 streams and JSON.
The integration script does not start Isaac automatically through regular pytest; the CPU action boundary checks are in `tests/test_adapter_contract.py`.
