# fill_pen_holder_semantic: Development Validation

This round of development acceptance is complete. Date: 2026-11-19, <gpu-host>;
shared environment / source / asset versions follow [sources.lock.json](../../../env/sources.lock.json).
The XSteer baseline is `a85fd84` plus this task's changes; the baseline commit is not treated as a version that already includes this task.

Task definition, thresholds, and reproduction commands are in the [task card](README.md). Raw evidence is in
`<workspace>/xsteer-evidence/fill-pen-holder-semantic/`; the local development directory is
`notes/xsteer-robodojo/fill-pen-holder-semantic/`. Public evidence has not been uploaded yet.

## Scene Preflight

- The 13 task assets were verified against the pinned revision, byte sizes, and SHA; both layouts keep the upstream original bytes.
- The head and both wrist RGB images for seed 0 were inspected, confirming the ordinary pens / highlighters / pen holder.
- Parent task reset and 10-step noop are both unsuccessful.
- Repeated soft resets of the parent task can be executed, but the returned object poses are not fully identical; this task uses a full rebuild.

## Acceptance Results

The official checker passed **4/4** on the final version, `check-task-render-final/summary.json.passed=true`,
and the wrapper printed `TASK_CHECK_VERIFIED passed=True`. This round included 16 full resets.

| Entry | seed 0 | seed 1 | failures |
|---|---|---|---|
| A: ordinary writing pens → highlighters | Pass | Pass | None |
| B: highlighters → ordinary writing pens | Pass | Pass | None |

For each condition / seed, the checks were: repeated-reset poses exactly identical, reset and 10-step noop unsuccessful,
fixture solve successful, and the success snapshot unsuccessful under the opposite instruction. The A/B initial- and final-state review images were inspected.
To fix ghosting at old positions after teleports in the fixture video, the shared camera refresh was moved to before each physics stepping segment,
after which the full checker, negative cases, and video validation were rerun on the final source.
The adapter, insertion / order / holding criteria, layouts, physical parameters, and the 1100-step limit were not modified.

```bash
source <workspace>/robodojo-env.sh
export PYTHONPATH=<workspace>/xsteer-robodojo-branch:<workspace>/RoboDojo:<workspace>/RoboDojo/XPolicyLab
python -u <workspace>/xsteer-robodojo-branch/platforms/robodojo/tools/check_task_isaac.py \
  --entry robodojo-semantic-fill-pen-holder-a robodojo-semantic-fill-pen-holder-b \
  --output <workspace>/xsteer-evidence/fill-pen-holder-semantic/check-task-render-final
```

The output above already exists; a rerun must use a new directory.

## Physical Negative Cases and Interfaces

In the final run directory `negatives-final/`, `report.json.passed=true`, and 6/6 negative cases behaved as expected:

| Negative case | Measured |
|---|---|
| Fill in order on the table without picking up the pen holder | All four pens correctly inserted, but holder-holding history missing, success=false |
| Complete in B order, judged with A | All four pens correctly inserted, ordering violation, success=false |
| Insert all four pens at the same time | All four pens correctly inserted, overlapping insertion / type-order violation, success=false |
| One highlighter missing | Ordinary pens complete, highlighters not complete, success=false |
| Put the pen holder down early after the first pen | All four pens correctly inserted at the end, but early release and no holding afterward, success=false |
| Last highlighter inserted upside down | Highlighter not complete, success=false |

Same-frame native/adapter RGB max difference 0, state max difference 0, decision disagreements 0.
This is a pass-through check of the same native buffer, not a comparison against an independent renderer.
In each case, repeated queries do not change the history; after restoring the initial snapshot, events are cleared and success=false.

## Final Video and Evidence Archive

`smoke-b-final/` covers B / seed 0: first hold the pen holder, then insert the two highlighters and then the two ordinary pens.
With all four pens in but the holder still held, success=false; after placing it back on the table and opening the grippers, success=true.
Same-frame RGB / state max difference 0, native / adapter decision disagreements 0.
The video of the three native RGB streams concatenated horizontally is `predicate_fixture_NOT_robot.mp4`: 1920×480, 25 fps,
146 frames, 5.84 seconds. The initial three camera views, the holding segment, and the final images were inspected; no ghosting at old positions was seen after the refresh fix.

Final local submission package: `notes/xsteer-robodojo/submissions/fill_pen_holder_semantic/`.
It contains `evidence/check_task/`, `evidence/negatives/`, `evidence/smoke_b/`,
`evidence/preflight/`, `evidence/provenance/`, a PR draft, and `MANIFEST.json`.
The SHAs of the 11 runtime files are identical before and after validation, and identical between local and <gpu-host>; the file manifest refers to this round's workspace rather than the baseline commit.
Failed trial runs remain in the original development directory and are not mixed into the final package. This records the workspace version at acceptance time;
the code was committed to `robodojo` together with the three semantic tasks; no PR was created and no Release was uploaded.

## CPU, Packaging, and Original-Task Regression

- Repository-wide `ruff check .` and `ruff format --check .` pass, 168 Python files.
- Repository-wide `pytest -q -rs`: 178 passed, 17 skipped; this task adds 16 CPU checks.
  Skipped items are other simulators, SDG, external RoboCasa samples / replay data, and optional dependencies; this is not treated as cloud CI passing.
- The builder generates 4 entries, of which 2 are this task's A/B, both with seeds `[0, 1]`.
- The two full SuiteEntry items of the original `classify_objects_semantic` match `a85fd84`;
  the shared adapter / snapshot, the original task class, and its temporal-criterion file are also byte-identical to that commit.
  The original diagnostic script was changed to call only its own entry builder, to avoid running other tasks after new tasks were added.
- Asset package-data was changed to match `env/assets-*.json`, so later tasks do not need to modify the packaging config each time.

## Development Issues Found

In the first fixture, each pen satisfied the parent task's insertion geometry, but transient velocity jitter from the contact solver made "continuously low velocity" unstable.
This was changed to a pose window relative to the pen holder, with CPU checks added for translation, rotation, and real-time state changes; the environment's physical parameters were not modified.
Holding likewise requires co-motion with the hand, to avoid counting a grasp merely because a gripper is near a lifted object.

This round used the state fixture allowed by the conventions to verify that the criterion is satisfiable, that A/B are distinguishable, and that the scene is correct.
No complete robot action expert was developed, and policy success rate, language-only OOD failure, and held-out generalization were not measured;
another workflow is responsible for annotation, and this task does not deliver annotation data.
