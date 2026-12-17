# RoboDojo new-task development and delivery workflow

Applies to subsequent OOD environment tasks such as semantic, spatial and rebind. Based on the repo's
[new-task conventions](../../docs/specs/tasks.md), [platform acceptance table](../../docs/contributing.md#5-delivery-and-acceptance)
and [PR template](../../.github/pull_request_template.md). This page is an execution convention within the platform and does not add acceptance gates for the core group.

A new task delivers the task implementation, condition entries and verification results. The platform-wide training / test task lists, the generic annotation exporter,
200-episode sample statistics and the like are a different kind of deliverable; this batch of OOD environments does not produce annotations. `reference_plan` is still kept per the SuiteEntry
convention, but it is not the same as annotation production. Task development acceptance, real robot solvability and policy Pilot are recorded separately.

## 1. Shared capabilities fixed once

| Shared capability | How later tasks use it |
|---|---|
| `adapter.py` native loader, reset/step, action/TCP/camera conversion | Reuse as is; no task-id special cases |
| `tasks.register()`, `TASKS`, `SOLVERS` | Add the task → parent-task mapping and a lazily imported solver |
| `get_task_success()` | Return success / rubric in the subclass; the native RewardManager uses the same check |
| `get_task_state()` / `set_task_state()` | Save / restore when there is temporal history; restoring A's trajectory still keeps B's goal configuration |
| `snapshot.py` | Reuse within its supported single-environment rigid-body scope; unsupported objects fail explicitly |
| `tools/check_task_isaac.py` | Reuse the official five checks and report verification; do not write another checker for each task |
| Versions, dependencies and patches in `env/` | Reuse the verified environment; only append fixed assets / layouts missing for the task |

The first task also filled in part of the infrastructure above, so later tasks need not redo it. Only new robots, object types or interface protocols
require changes to shared capabilities and the corresponding regression; problems specific to a parent task must not be solved by loosening the success check.

## 2. Each task goes through only these six steps

| Stage | What to do | Condition to move to the next step |
|---|---|---|
| ① Task card | Decide mother / task ID, split, A/B, the single perturbation factor, positive/negative examples, whether reset changes, solve type | Instruction and success definition agree; what is not constrained is stated explicitly |
| ② Scene precheck | Read the actual layout and asset category / label / count; fix the seed mapping; check asset digests; look at head and wrist RGB | The scene really contains the target objects; reset is stable and not initially successful |
| ③ Minimal implementation and CPU quick check | Parent-task subclass, a single success logic, necessary history state; register SOLVERS / variants / predicates | Temporal and negative-example CPU tests pass; builder entry count, parameters and seeds are correct |
| ④ Single-seed debugging | Limit the official checker to one seed; construct the physical positive/negative examples this task needs, check the actual RGB | Failures found are located and fixed, not passed by enlarging thresholds |
| ⑤ Full acceptance after freezing | Fix this round's source file digests, check all A/B and pilot seeds of this task; look at the review images | Official five checks pass; all expected negative examples are rejected; scope recorded truthfully |
| ⑥ Tidy up and commit | Fill in the task card / VALIDATION, rebuild the dev suite, archive the final evidence, write the summary per the PR template | Evidence matches the source, commit scope is clear, push only after review |

Start by copying the [task doc template](tasks/docs/TEMPLATE.md). Semantic usually changes instruction interpretation and success conditions; spatial
may need layout changes; for rebind, role mapping must be kept in sync between instructions and checks. Whether to modify reset is decided by the specific design
and cannot be determined mechanically by split. A/B changes only the target factor of the design; common initial-state fixes must be reproducible and explicitly recorded.

## 3. Keep quick checks and formal acceptance separate

### CPU: first confirm you are importing this worktree

With multiple worktrees, an editable install may point to another copy of the code. Set the path explicitly every time; seeing the command exit 0 is not enough,
you must also check that the new task actually appears in the suite.

```bash
cd "$XSTEER_REPO"
export PYTHONPATH="$XSTEER_REPO:$ROBODOJO_REPO:$ROBODOJO_REPO/XPolicyLab"
python -c 'import platforms.robodojo.adapter as m; print(m.__file__)'
ruff check .
ruff format --check .
python -m pytest -q -rs
python scripts/build_suite.py --platform robodojo --version dev
```

Keep the CPU skip list; a skip due to a missing simulator or external data does not mean the corresponding acceptance passed.
Do not rerun the platform annotation pipeline for ordinary tasks, and do not describe local CPU checks as GitHub CI having passed.

### Isaac: serial, incremental, full run last

First activate the environment per [env/README.md](env/README.md), and confirm that the GPU has no heavy simulation from other tasks.
Start the next process only after one process exits and its child processes are confirmed to have ended; do not kill other people's processes.
`EVIDENCE` must be a new directory outside the repo, separate for each round, so that an old summary is not mistaken for a new result.

```bash
cd "$ROBODOJO_REPO"
# Development only: --seeds is a COUNT, not a seed ID.
python "$XSTEER_REPO/platforms/robodojo/tools/check_task_isaac.py" \
  --entry "$ENTRY_A" "$ENTRY_B" --seeds 1 --output "$EVIDENCE/quick"

# Run task-specific counterexamples after the quick check is satisfactory.
# Final acceptance: all seeds declared by both entries; no --seeds limit.
python "$XSTEER_REPO/platforms/robodojo/tools/check_task_isaac.py" \
  --entry "$ENTRY_A" "$ENTRY_B" --output "$EVIDENCE/check_task"
```

`--entry` prevents rerunning the entire platform every time once the next 20 tasks accumulate; other entries in the same group are still used by the official checker as counterfactual
peers. If the shared adapter / snapshot changed, additionally run regressions on the affected old tasks.
Do not also call the bare `scripts/check_task.py`: the wrapper already runs the same core checks.

Reference timings for the first task on one RTX PRO 5000: full A/B × 2 seeds took about 11 minutes (including 16 full resets),
four physical negative examples about 3 minutes, and the single-seed per-object video smoke about 2 minutes. These are observations from that run,
not time limits for new tasks. While a process is still making progress, do not stop and rerun it just because it is slow; check the logs / child process state first.

| Change | What needs rerunning |
|---|---|
| Only task docs, PR description or evidence directory changed | Links, artifact integrity and source digests; no GPU rerun |
| Task instruction, kwargs, check or history logic | Affected CPU tests, the task's positive/negative examples and the task's full checker |
| reset, layout, assets or rendering behavior | Add repeated resets, manual inspection of the relevant RGB and necessary physical verification |
| Shared action / TCP / camera conversion or snapshot | Interface regression on affected official tasks / own tasks, then new-task acceptance |

There is no need to record video every time while debugging; when the process needs to be shown at the end, generate one and state whether it is a robot rollout or a state fixture.
A zero same-buffer RGB difference only proves the pass-through is consistent; it does not prove the image has no ghosting or that the scene is correct, so you still need to look at the images.

By default, acceptance of a new task focuses on accurate success checks, distinguishable positive/negative examples and correct environment construction. main's
`docs/specs/tasks.md` §2 allows a direct state solve; a full pick-and-place planner is not required for each task.
Keep the entry's reference_plan stages and predicates. When there is a specific layout, collision or reachability concern,
add a targeted action check; the full action debugging of the first task should not become a fixed cost for later tasks.

## 4. Fixed deliverable structure for one task

```text
platforms/robodojo/
  tasks/<task_id>.py                    # subclass + single check + solve
  tasks/__init__.py                     # update parent-task mapping and SOLVERS
  tasks/docs/<task_id>/README.md        # task card
  tasks/docs/<task_id>/VALIDATION.md    # commands, versions, results, evidence and limitations
  variants/<track>/<split>.py          # add this task's SuiteEntry
  tests/test_<task_or_shared_rule>.py  # valid / invalid conditions
  predicates.py                       # append only when a new predicate is needed
  env/layouts/<task_id>/               # add only when layouts need to be fixed / modified
  env/assets-<task-id>.json             # add only when there are incremental assets
  tools/                              # add only task checks that existing tools cannot cover
suites/robodojo/dev.json                # generated by the builder, do not edit by hand
```

Review evidence goes outside the repo, using the same set of directory names. The structure below is an archiving convention within the platform; `MANIFEST.json`
is not a core schema and is not read by the evaluation program.

```text
<task_id>/
  README.md                            # evidence index and conclusions
  PR.md                                # commit description written per the repo PR template
  MANIFEST.json                        # scope, verification results, provenance and all file digests
  evidence/check_task/{summary.json,review.jpg}
  evidence/negatives/                  # physical negative examples this task actually needs
  evidence/smoke/                      # when needed: RGB, reports, clearly labeled videos
  evidence/provenance/                 # source / layout / asset checksums and versions
```

Archive only the final results that match the source; failed trial runs, old images and exploration logs stay in the original debugging directory and are not mixed into the formal evidence.
For public review, attach addresses the reviewer can access; local absolute paths cannot serve as public links. Whether to push, open a PR or upload a
Release is decided by the current commit authorization; finishing local tidy-up does not perform these operations automatically.

## 5. Retrospective of the first task

| Where time was actually spent this time | How to avoid repeating it |
|---|---|
| On first look the layout's categories did not match the user's target, and the file suffix did not equal the run seed | Before starting, check JSON + three RGB views + category / label / count; fix the seed source |
| The first task also had to wire up own classes, parent configs, the success hook and history snapshots | Now part of the shared capabilities; new tasks only implement the protocol and do not copy the adapter |
| The native second soft reset failed its stability check | Verify repeated resets first; declare rebuild_on_reset only when really necessary, keeping the native stability checks |
| Arbitrary pen poses were unstable | Place them sensibly using the asset metadata's side/up, then do a real settle; do not loosen thresholds to pass tests |
| Correct final basket assignment could still be in the wrong order | Temporal tasks record goal-independent entry and completion events; checks are read-only, and A/B interpret the same history according to the current goal |
| Ghost images of old objects after teleporting; simply adding renders did not fix it | Reuse the render product refresh after explicit state writes; ordinary steps do not rebuild; look at the images at the end |
| A forced Isaac exit may return 0 | Use the wrapper, check the real summary, entry count and review images; the output directory must be new |
| The editable package pointed to another worktree, and the suite unexpectedly generated 0 entries | Set PYTHONPATH every time; check the actual module path and generated entries |
| After a new task joined the same split, an old diagnostic script iterated over other tasks | A split's `build()` aggregates all entries; task diagnostics use their own builder or filter explicitly by task ID |
| Pens in a hand-held container were already at rest, but instantaneous contact velocity still jittered | First compare geometry and the real relative pose; judge settling with a unit-bearing, testable relative-pose window, without loosening the insertion geometry or changing physics parameters |
| During debugging, heavy checks were once launched in parallel, and stopping the outer process left child processes behind | Serial on the same GPU; record your own process tree and confirm child processes have exited before starting the next run |
| A full check was interrupted because it took long, then rerun | Quick check first, then freeze and run the full check; estimate time from the known reset cost; do not launch the full run repeatedly |
| Aligning the mug's functional point directly with the hook caused a collision that flung it away | A functional point is not a collision-free placement pose; calibrate only the solve fixture's insertion offset, keep the initial layout and check, then verify it stays hung after release |
| The new task only replaces assets, and the goal has no mutually exclusive conditions | Do not add A/B or ordering artificially; mark counterfactual as not applicable, and re-check the formal split definition against the actual perturbation |

Conditions already satisfied and conditions not yet proven are always kept separate: a state fixture can prove the check is satisfiable and that the container can hold the object and settle,
but cannot prove robot pick-and-place is reachable, policy success, or that language-only necessarily fails. To confirm that "real execution will not fail
because of the environment", action verification of reachability, collision and grasping is also needed; citing the checker's pass rate alone is not enough.
