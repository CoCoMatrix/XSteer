# classify_objects_semantic: Task Card

The base task is the official `classify_objects`, the new task ID is `classify_objects_semantic`, and the split is
`semantic`. Categories use the asset names `pen / action_camera / toy_car`; publicly they are called pen / camera / car.
For this round's pass scope and evidence location, see the [development validation record](VALIDATION.md).

| Field | This task |
|---|---|
| Base task → new task | `classify_objects` → `classify_objects_semantic` |
| Track / split | `instruct / semantic` (per the task design conventions) |
| Entries A / B | `robodojo-semantic-classify-objects-a` / `robodojo-semantic-classify-objects-b` |
| Counterfactual group | `robodojo-classify-objects-semantic-order` |
| Change | Refer to the three object categories by functional semantics, and specify the category placement order |
| Initial state | A/B share two official layouts with unmodified positions; pilot seeds `[0, 1]` |
| solve type | Directly set object states + real physics settling; not a robot action solution |
| Current status | New-task development acceptance 4/4; additionally completed real A/B pick-and-place for seed 0; policy pilot not yet evaluated |

## Submitted Files

The paths below are relative to `platforms/robodojo/`; shared integration capabilities are reused by the whole platform.

| File | Content |
|---|---|
| `tasks/classify_objects_semantic.py` | Base task subclass, reset state clearing, native success-check hook, fixture solve |
| `tasks/_sorting_order.py` | Goal-order-independent event history, read-only temporal success check |
| `tasks/__init__.py` | Base task mapping, lazily loaded SOLVERS |
| `variants/instruct/semantic.py` | A/B instructions, kwargs, seeds, reference_plan |
| `predicates.py` | Three task-prefixed category completion predicates |
| `env/layouts/classify_objects_semantic/` | Two fixed layouts; sources in the sibling `.sources.json` |
| `env/assets-classify-objects-semantic.json` | Versions and digests of 41 incremental assets |
| `tests/test_sorting_order.py` | CPU negative examples: six orders, early entry, missed placement, mixed baskets, restore, etc. |
| `tools/validate_classify_objects_semantic.py`, `tools/check_sorting_negatives.py` | Physics negative-example and observation evidence generation for this task |
| `tasks/docs/classify_objects_semantic/` | This task card and validation record |

The generated manifest is at `suites/robodojo/dev.json` in the repository root, produced by the official builder.
For general new-task integration and reuse boundaries, see the [development workflow](../../../TASK_WORKFLOW.md); this task does not require later contributors
to copy the adapter, snapshot, or every diagnostic script.

## Instructions and Success Conditions

- A: item used for writing → item used for taking photos → miniature road vehicle.
- B: miniature road vehicle → item used for taking photos → item used for writing.
- Both use the same layout; each category gets its own basket, and the basket mapping can be chosen freely but cannot be changed midway.
- The next category may be placed only after all objects of the current category are stably placed and released. The order within a category and the arm used are not constrained.
- Touching / grasping early is not a violation; an early valid placement of a future category is permanently recorded as a violation.
- In the end, all objects are still in the correct baskets, both grippers are fully open, and both arms are back at their home poses.

`_sorting_order.py` stores goal-independent placement events and judges them read-only against the current `category_order`.
`classify_objects_semantic.py` is an upstream subclass that updates events on actual physics steps; repeated
`check_success` queries do not advance the stage. The short instruction, detailed instruction, SuiteEntry, and success check share the same category configuration.

A valid placement uses the object's full bounding box rather than only the object center: the basket rim is inset by 3 mm, with a vertical tolerance of 5 mm;
linear velocity at most 0.03 m/s, angular velocity at most 0.5 rad/s; TCP at least 0.03 m from the object bounding box,
satisfied continuously for 0.12 s. The TCP distance is conservative geometric evidence of release and is not equivalent to real contact sensing.
Events record both the time of first entry into the basket and the time of subsequent stable completion; an early placement cannot be masked by a future category settling more slowly,
and setting all objects to the final state at once and simply waiting for them to settle one after another does not count as satisfying the order.

## Layouts and reset

`env/layouts/classify_objects_semantic/0.json` and `1.json` come from official layout set 0's
`classify_objects_3.json` and `classify_objects_4.json`, respectively. Each contains 2 pens, 3 cameras, and 3 toy cars.
Source versions and original SHA-256 are in `env/layouts/classify_objects_semantic.sources.json`.
Object positions were not adjusted separately for A/B; the original JSON files are unchanged.

These two seeds are **pilot seeds** already used for design and can no longer be used as official held-out evaluation seeds.
The new task fixes seeds through an explicit file mapping and does not depend on how many other official layouts the server has installed.

The first run found that the native soft reset failed the stability check on the second reset, so this task declares
`rebuild_on_reset=True`, fully rebuilding the environment on every reset. The stability check was not disabled and objects were not frozen.
The actual check status for initialization and repeated resets is recorded in the validation report.

## Integration

After Isaac starts, `tasks.register()` adds the platform task directory to the search path of `task.RoboDojo.tasks`.
Tasks are still loaded via the native `load_task_class`; upstream task files are not copied or rewritten.
`TASKS` specifies which base task's YAML and `_task.yml` settings to inherit, keeping classify_objects'
teleop physics stability parameters. The task's own layouts are configured by the task's `configure_evaluation()`.
`SOLVERS` are imported lazily, so CPU suite building does not start Isaac.

Owned tasks return `{"success": bool, "rubric": dict}` via `get_task_success()`; the adapter
only forwards this generic result and adds no task-name branches. The optional `get_task_state()` / `set_task_state()`
handle the task's own temporal state. When adding a task, reuse these hooks and then register your own task and predicates.

Snapshots store rigid-body poses / velocities, robot joints / control targets, and the task event history; on restore they keep the `category_order`
selected by the most recent reset, so a snapshot of A's successful trajectory does not make B succeed. Snapshots currently support only a single environment,
Rigid / Geometry, and tasks that explicitly provide the task-state interface, and do not promise bit-exact replay of the PhysX contact cache.
After explicitly teleporting objects and after restoring a snapshot, the tiled camera's render product is rebuilt: in the current runtime, merely adding renders
or clearing accumulation still retains images of old positions. This refresh does not advance physics or process RGB; ordinary `step()`
does not rebuild the camera. Full three-camera pick-and-place videos of A/B for seed 0 were also saved and spot-checked; see VALIDATION.
This does not guarantee continuous-motion image quality for all policies and seeds.

## Validation Commands

First install the shared environment per the [environment instructions](../../../env/README.md), then download missing assets at the fixed revision in
`env/assets-classify-objects-semantic.json` and verify digests.
Do not put output videos, run logs, or assets into Git.

```bash
export PYTHONPATH="$XSTEER_REPO:$ROBODOJO_REPO:$ROBODOJO_REPO/XPolicyLab"
# EVIDENCE must be a new absolute directory outside the source repository.
cd "$XSTEER_REPO"
python -m pytest -q platforms/robodojo/tests/test_sorting_order.py \
  platforms/robodojo/tests/test_native_tasks.py platforms/robodojo/tests/test_adapter_contract.py
python scripts/build_suite.py --platform robodojo --version dev
cd "$ROBODOJO_REPO"
# Isaac-safe wrapper: invokes the same unmodified check_task checks, closes the
# application, and verifies the report before returning its exit status.
python "$XSTEER_REPO/platforms/robodojo/tools/check_task_isaac.py" \
  --entry robodojo-semantic-classify-objects-a robodojo-semantic-classify-objects-b \
  --output "$EVIDENCE/check_task"
python "$XSTEER_REPO/platforms/robodojo/tools/validate_classify_objects_semantic.py" \
  --seed 0 --smoke-only --output "$EVIDENCE/smoke"
python "$XSTEER_REPO/platforms/robodojo/tools/check_sorting_negatives.py" \
  --output "$EVIDENCE/negatives"
```

Run the three Isaac commands sequentially, not in parallel; do not additionally run bare `scripts/check_task.py`.
During debugging you may add `--seeds 1` to the wrapper first, but this restriction must be removed for submission acceptance. The full A/B English instructions are generated by
`build()` in `variants/instruct/semantic.py` and saved in the dev suite; no separate copy of the instructions is maintained here.

`solve()` follows `docs/specs/tasks.md` and uses a fixture that directly sets object states to check the success check and A/B
distinguishability. After objects are put down, real physics steps run, and events are generated by environment sampling; success and events are not injected.
Objects of the same category may be placed at the same time and then wait for stability together; the next category is placed only after that wait completes.
Placement poses come from the asset metadata `active.place.side/up`, and the success check is not relaxed in response to individual failures.
This method verifies final-state containment, settling, and that the success check can be satisfied; it **does not show that a robot completed the pick-and-place**; video file names are explicitly
labeled `predicate_fixture_NOT_robot`. This round also completed real A/B pick-and-place validation for seed 0 as supplementary evidence;
it is not a required acceptance item for every new task, and the policy success rate has not yet been evaluated.

This task does not deliver annotations, training data, or visual steering data.
