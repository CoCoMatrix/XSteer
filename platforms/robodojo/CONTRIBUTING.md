# RoboDojo two-developer workflow and new-task onboarding

The shared interface lives in `platforms/robodojo/adapter.py`; each task lives in `platforms/robodojo/tasks/`.
Follow the repo's [platform guide](../../docs/contributing.md), [new-task conventions](../../docs/specs/tasks.md)
and [interface conventions](../../docs/specs/interfaces.md). Code and commits use English; documentation may be in Chinese.

## Branches and directories

The shared development baseline for Instruct tasks is `robodojo/instruct` (formerly the `robodojo` branch). Before committing, first tidy up the task implementation and acceptance evidence, then decide whether to push according to the authorization at the time; merging into main still follows the project requirements:
a PR, at least one reviewer, CI passing, then squash merge. A branch push by itself does not trigger CI in this repo
(the workflow only listens to main pushes and pull_request), so equivalent local check results are kept as well.

The two developers can each open task branches from the shared branch, for example:

```bash
git fetch origin
git switch -c robodojo/task-example origin/robodojo/instruct
```

Shared task branches use the `<platform>/<topic>` naming. Do not recreate a branch named `robodojo`;
it would conflict with the Git ref paths of `robodojo/...`. Annotation branches are maintained separately and are not renamed along with these task branches.

Each person uses a separate worktree; heavy simulations on the same GPU run sequentially, to avoid both sides loading Isaac and competing for GPU memory.
Changes to the shared adapter are reviewed together on the shared branch; task changes should land in each task's own files as much as possible.
If the shared baseline has not been merged into main yet, a task PR can first use the shared branch as its base; after the baseline is merged, adjust the task PR's base.

| Location | Responsibility |
|---|---|
| `env/` | Shared version pinning, patches, asset lists and installation notes |
| `adapter.py` | reset / step, action layout, TCP / camera conversion, observation and check interfaces |
| `tasks/<task>.py` | New task's upstream subclass, scene setup and `solve()`; states explicitly whether it executes actions or is a state fixture |
| `tasks/__init__.py` | External task discovery, parent-task config mapping and `SOLVERS` |
| `tasks/docs/<task>/` | Each task's README task card and VALIDATION record |
| `variants/<track>/<split>.py` | Each person's `SuiteEntry` definitions, including kwargs, seed, instruction and reference plan |
| `predicates.py` | Registers custom success predicates when needed; names use a task prefix to avoid collisions |
| `tests/` | CPU contract checks and each task's valid / invalid condition checks |
| `tools/` | Comparison verification and artifact generation in separate Isaac processes |

`variants` generates `suites/robodojo/dev.json` via the project command. Do not hand-write a fake suite to make smoke green.
Videos, run results, assets and training data go to shared storage; commit the corresponding paths, versions, seeds, commands and checksum lists.

## How far the current interface can be reused

XSteer loads `entry.task` through the native loader and does not build a separate task registry. The native task's Python class,
same-named YAML, `_task.yml` settings and the corresponding layout / assets are managed by RoboDojo.
The current adapter has removed the stack_bowls allowlist and the bowl label, and uniformly reads labels and checks from the native scene.
Changes to task / layout_set / constructor parameters on the same adapter trigger a rebuild of the native environment; a seed change usually runs a native reset.
A task can declare `rebuild_on_reset=True` to do a full rebuild when repeated soft resets are unreliable, still keeping the native stability checks.

`task_kwargs.layout_set` selects the layout set; other parameters are forwarded through `create_eval_env(..., **kwargs)` as long as
they are explicitly declared in the native task constructor's inheritance chain. All parameter changes take part in the rebuild decision.
When modifying native tasks, explicitly declare the accepted parameters; do not rely on `**kwargs` alone to swallow unknown keys.

The native loader searches `task.RoboDojo.tasks.<task_name>` and the same-named class. Own tasks use `tasks.register()`
to add the platform directory to the native package search path; declare the parent-task config in `TASKS` and register acceptance functions in `SOLVERS`.
Native tasks are unaffected. Own tasks can use `configure_evaluation()` to configure a fixed seed-to-layout mapping.
For the first implementation see [classify_objects_semantic](tasks/docs/classify_objects_semantic/README.md); the upstream source needs no changes.

The control mapping is still limited to a single environment with bimanual X5; other configurations raise an explicit error. Not all native tasks, object types and seeds
have completed simulation verification, especially extra robots, fluids and full deformation state.

The `check_success` of native tasks uses the official reward latch; the rubric is reported by the official nested-condition interpreter.
Own tasks can return `{"success": bool, "rubric": dict}` via `get_task_success()`; the adapter
passes the generic result through without branching on task name. The semantic sorting subclass also registers the same temporal check with the native RewardManager;
the category-completion predicate of the reference plan is registered. A state fixture does not mean robot pick-and-place succeeds.
Runtime simulator object poses and check details are provided only through privileged_state, and event history is used for task snapshots;
neither is mixed into policy observations.

## Development order for each new task

Follow the six steps in [TASK_WORKFLOW.md](TASK_WORKFLOW.md): task card → scene precheck → minimal implementation and
CPU quick check → single-seed debugging → full acceptance after freezing → tidy up and commit. Copy docs from the
[task template](tasks/docs/TEMPLATE.md), and add new entries to the [task index](tasks/README.md).

When the public action / TCP / camera interfaces are verified and unchanged, reuse them directly; add official /
adapter comparisons only when the related behavior changes or a problem appears, rather than repeating platform onboarding for every new task. When a comparison is needed, keep state, camera K/T, RGB and check results,
and distinguish same-buffer pass-through from independent trajectory differences. Full acceptance reuses `tools/check_task_isaac.py`, run with this task's
entry IDs; do not rebuild the adapter or checker for each task.

The first task has completed development acceptance for A/B × two pilot seeds; see the
[verification record](tasks/docs/classify_objects_semantic/VALIDATION.md). A state fixture does not prove robot pick-and-place is reachable.
This worktree does not handle the annotation pipeline owned by another agent; new OOD tasks do not need production annotations.
