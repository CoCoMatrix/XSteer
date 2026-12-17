# classify_objects_semantic Development Validation (2026-11-19)

Task implementation and interface integration are complete; the current results are development / pilot validation, and the official evaluation set is not frozen.
The machine is <gpu-host>, bimanual ARX X5, Isaac Sim 5.1;
source and assets use the versions in [sources.lock.json](../../../env/sources.lock.json).
For task semantics and the file list, see the [task card](README.md); later tasks reuse the [template](../TEMPLATE.md).

## Versions and Evidence Archive

- XSteer source at validation time: `4324778` baseline plus this task's changes; the runtime file digests link this commit to the validation artifacts; the baseline SHA must not be treated as a commit that already contains this task.
- RoboDojo source: `fbfbbcb3801397fa00dcffaef3ca64d97c3fe76f`.
- Asset revision: `1127bda94f172d757386945af3eb3a6754d1a4e6`.
- The 2026-11-19 cleanup only adjusted documentation and the delivery directory; the 9 recorded runtime file digests still match the last GPU validation.
- Standard evidence directory names are `check_task/`, `negatives/`, `smoke/`; runtime file digests are stored as
  `provenance/validated-runtime-sha256.json`; the overall manifest is `MANIFEST.json` in the submission package.
- The current evidence is still on the development machine / <gpu-host>; no Release has been published and no PR has been created. The server paths below are the real original locations,
  not public download links for all reviewers; an accessible archive location should be attached when the PR is created later.

## Positive Examples and Acceptance Interface

`check_task_isaac.py` calls the unmodified `xsteer.check_task.main`, and is responsible only for the Isaac lifecycle and
verifying the report after exit, to avoid mistaking the 0 status from a forced simulator exit for an acceptance pass.

| Entry | Pilot seed 0 | Pilot seed 1 |
|---|---|---|
| A: pen → camera → car | Pass | Pass |
| B: car → camera → pen | Pass | Pass |

Neither entry has `failures`; `summary.json.passed=true`. Each seed covers: consistent poses across repeated resets,
no success after reset and 10 noop steps, success after running the fixture, and failure after loading the success snapshot under the opposite instruction.
The review image contains both instructions and the initial / final RGB; the final images were checked for ghost images of objects from before teleporting, and none were found.

```bash
source <workspace>/robodojo-env.sh
export PYTHONPATH=<workspace>/xsteer-robodojo-branch:<workspace>/RoboDojo:<workspace>/RoboDojo/XPolicyLab
python -u <workspace>/xsteer-robodojo-branch/platforms/robodojo/tools/check_task_isaac.py \
  --output <workspace>/xsteer-evidence/classify-objects-semantic/check-task-full
```

Use a new output directory for reruns. The full artifact root directory is:
`<workspace>/xsteer-evidence/classify-objects-semantic/`.

## Negative Examples and Observation Checks

All four categories of Isaac negative examples in `tools/check_sorting_negatives.py` pass their expected checks:

| Construction | Actual result |
|---|---|
| One car left unplaced | Order still valid, but category not complete, success=false |
| Completed in B's order, judged with A | All objects sorted, but order violated, success=false |
| All categories placed at the same time | Final state complete, but first-entry times do not satisfy the order, success=false |
| Two pens put in different baskets | Category/basket violation, success=false |

Repeatedly reading the success check does not change the event history; after restoring the initial snapshot the history is empty. The report is at
`negatives-refreshed/summary.json`, `passed=true`.

`tools/validate_classify_objects_semantic.py --seed 0 --smoke-only` saved three raw RGB streams,
per-object progress, and video. All 8 objects were validly placed, the event count is 8, and the final success check is true. For every recorded action step,
the adapter observation was compared with the same native frame buffer: max RGB difference 0, max state difference 0; native RewardManager
and adapter success agree. This is a same-buffer handoff check, not a new independent-process trajectory comparison.
The report / video are at `smoke-refreshed/report.json` and
`smoke-refreshed/a/predicate_fixture_NOT_robot.mp4`.

## CPU and Resource Verification

- Full-repo CPU pytest: 162 passed, 17 skipped; skips do not count as Isaac acceptance.
- Full-repo Ruff check and format check pass (162 Python files); rechecked before submission on 2026-11-19.
- Full-repo CPU pytest rerun during the 2026-11-19 cleanup: still 162 passed, 17 skipped.
  Skipped items involve uninstalled simulators, external RoboCasa examples / replay data, SDG, and pyarrow; no claim is made that full cloud CI has passed.
- The official builder generates 2 SuiteEntries, each with seeds `[0, 1]`.
- SHA-256 of the 9 relevant runtime source files are identical on the local machine and the server.
- All 41 files in this task's incremental asset manifest were verified for size and SHA, at fixed asset revision
  `1127bda94f172d757386945af3eb3a6754d1a4e6`.
- The digests of the two layout JSONs equal the upstream files; initial object positions are unchanged.

## Image Scope and Limitations

After explicit teleporting, merely rendering / clearing accumulation once left ghost images of objects; rebuilding the tiled camera render
product eliminated them. This handling is used for the fixture and snapshot restore; it does not change image pixels or physical state.
A small real-motion check was also done: adding 0.2 rad to the left wrist's last joint over 30 action steps. The mean absolute difference of the three cameras'
RGB before and after refresh is about 2.52–3.29 / 255, and the robot state and object pose differences are 0; no obvious ghosting like that in the teleport
test was observed. It does not cover image quality for large motions, grasping, or full policy rollouts.

`solve` uses the state fixture allowed by the documentation: placement poses come from asset metadata, objects settle under real gravity,
and events are sampled from real simulation steps, with no success events injected. It shows that the success check can be satisfied and that A/B are distinguishable; it **does not show that robot
per-object grasping / placement is reachable, policy success, or language-only baseline failure**.

OOD annotation and training data export are out of scope for this task. The two seeds already used for design cannot be used as held-out seeds.

## Additional Real-Motion Validation and Acceptance Criteria

On 2026-11-19, the online main `41097e2573719913ad22576fca554aa2993b3208` was re-read:
`docs/specs/tasks.md` §2 allows a direct-state `solve`, with the goal of the success check being satisfiable and conditions distinguishable,
and does not require every new task to write a separate robot pick-and-place planner. The digest of main's `xsteer/check_task.py` is the same as the version this task ran.
Therefore, the 4/4 checker, the four physics negative examples, and the review image above complete the success-check development acceptance for the current task.
The stages and predicates of `reference_plan` are retained; it does not require implementing an automatic pick-and-place controller.

At the user's additional request, joint-motion validation was run sequentially on the same GPU; the environment, layout, success conditions, and step limit were not changed.
A standalone validation script uses ground-truth poses and native cuRobo, and all robot actions are executed via adapter.step.

| Condition / seed | Run directory | Action steps | Result |
|---|---|---:|---|
| A / 0 | `run-a-09` | 1076 / 1100 | 8 objects really grasped and released into baskets; after homing/opening grippers, success=true |
| B / 0 | `run-b-05` | 1008 / 1100 | 8 objects really grasped and released into baskets; after homing/opening grippers, success=true |

Both runs used the same execution script; each raw output contains `report.json`, `actions.jsonl`, `robot_actions.mp4`,
stage screenshots, the actual runtime source, and digests. Per-step native/adapter success checks never disagreed; when real placement events were re-judged offline,
the corresponding order passed and the opposite order was rejected. The videos and logs are actual joint motions, not state fixtures.
Post-hoc digests of the 9 recorded runtime files all match.

Server directory: `<workspace>/xsteer-evidence/classify-objects-actions/`.
Local development archive: `notes/xsteer-robodojo/classify-objects-action-validation/`; the
standard paths in the submission package pending review are `evidence/robot_actions/a/`, `evidence/robot_actions/b/`.
This round shows that physical action solutions exist for both conditions at pilot seed 0; it does not represent policy success rate, action validation for seed 1, or OOD effect.
Later tasks are accepted by default with success-check positive/negative examples, the checker, and the review image; targeted action checks are done only when there is a specific reachability concern.
