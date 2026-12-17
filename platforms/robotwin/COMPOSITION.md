# RoboTwin Composition

On the development branch `robotwin/instruct`, four task groups are added; in each group A/B share the physical initial state and only swap the order of three complete manipulation segments.
This stage does not change other splits and does not modify upstream tasks. The added oracles, checks and recordings do not enter D0.

| ID | Three seen manipulation segments (A order) | B order |
|---|---|---|
| RT-COMP-001 | Mouse onto mouse pad → press stapler → phone onto regular stand | Phone → stapler → mouse |
| RT-COMP-002 | Empty cup onto coaster → flip switch → bowl onto plate | Bowl → switch → cup |
| RT-COMP-003 | Bimanual block handover and place on blue platform → press bell → mouse onto pad | Mouse → bell → block handover |
| RT-COMP-004 | Open drawer and put in Rubik's cube → flip switch → bowl onto plate | Bowl → switch → drawer storage |

Within the three manipulation segments, seen skills are reused; pick and place each count as one step in the subtask audit.
Objects, destinations and training relations are unchanged; no new words, no changed bindings, no Motion obstacles.
The switch uses the target joint state of the original parent task; the drawer segment adds no closing action absent from training.

## Implementation

`composition_catalog.py` defines the four groups; `variants/instruct/composition.py` registers eight candidates.
The native task components share one SAPIEN scene and one pair of robots; component attributes are independent, and actions call the same environment.
Each component reuses native assets; A/B does not take part in scene sampling. The tableware group assigns positions within the original sampling range;
the drawer group moves the plate to the side (x=-0.20 m, y=-0.17 m), out of the drawer's sweep;
this position lies outside the parent task's original plate position range; a single-segment oracle control keeping the full layout was run, verifying that the skill can still be completed.
Policy evaluation must still use the single-segment success rate on the same layout; oracle solvability cannot be used to claim the position change has no effect on policies.
The initial state rejects geometric overlap between components.
Some asset types are fixed to versions allowed by the parent tasks, to avoid duplicate categories and differing instruction objects in the same scene.

The three manipulation segments run consecutively, without resetting the scene, teleporting objects or directly setting success states.
The reference actions add retreat after release, and lift and approach paths in the shared scene; the default single-segment success does not replace whole-chain success.

`CompositionEvidence` reads contacts, native goals and joint states at every physics step, and maintains separate A/B order monitors.
A segment may start only after the previous one is complete; once an out-of-order event occurs it is kept, and repeated execution cannot clear the failure.
Pick-and-place requires a real two-finger grasp, target support, release and 125 consecutive stable steps; bimanual handover requires, after leaving the support surface,
detecting in turn a left-arm-only grasp, a simultaneous grasp by both arms and a right-arm-only grasp. Putting the object back on the table and then picking it up with the right arm does not count as a handover.
The bell and stapler keep native contact events; the switch records an activation event when it reaches the native joint target for 25 consecutive steps under real finger contact,
and the subsequent retreat does not require keeping the switch pressed. Persistent goals such as object placement must still hold at the end of the whole chain.
Adapter snapshots save the evidence and order progress; the criteria do not read the index of the segment the oracle is currently executing.
The switch is fixed to the 135° orientation allowed by the parent task, and A/B use the same configuration. The reference grasp check first converts gripper coordinates into
planner end-effector coordinates; after the handover, the block is released 35 mm above the blue platform, waiting for real support and stability, to avoid a low receiving grasp point
causing the palm to hit the table. The drawer reference action places the Rubik's cube at the far side of the opening and retreats along the gripper's approach direction.

## Subsequence audit

Entry point: `python -m platforms.robotwin.tasks.audit_composition --manifest TRAIN_MANIFEST --output REPORT`.
The input is a training segmentation manifest. A conservative projection onto `(action primitive, object category)` is used, ignoring destination and instance differences;
unknown categories act as wildcards in the collision check; an unknown category cannot serve as evidence that a subtask is seen.
Bimanual stage intervals may overlap: all linear orders allowed by the temporal partial order are traversed; sorting by start frame alone and then claiming absence is not allowed.
Every candidate full sequence is checked as a non-contiguous subsequence against every training episode, and the seen samples of each segment are recorded.

The current local sample covers 40 training tasks and 154 episodes; none of the eight sequences match, and every segment has seen evidence.
See the report at `tests/evidence/composition/training-sample-audit.json`. This is not the final full D0 audit;
before the formal freeze, it must be rerun on the complete segmentation list of the final D0.

There is also a check at the level of native task definitions, `audit_composition_inventory.py`: for all 40 `load_actors`
of the locked version it performs a conservative upper-bound analysis of asset categories and counts, allowing all random choices, merging branches and enlarging loops.
For example, although the candidate table of `place_a2b_left` contains a mouse, a stapler and a phone, it creates only two objects each time, so these three
subjects cannot appear together. Unknown construction rules are treated as arbitrary assets and cannot be used to prove exclusion.
None of the four groups can be embedded in the subject configurations of these native tasks, so their A/B sequences cannot be subsequences of these tasks either.
See the results and per-file hashes in `tests/evidence/composition/native-inventory-audit.json`.
This check covers only the task objects of the official task definitions, and does not replace an audit of extra generators, modified tasks or clutter manipulation in the actual D0.

## Verification and metrics

Development seeds are 100000 and 100001; formal seeds are not used for tuning.
Run `scripts/check_task.py --platform robotwin --entry RT-COMP-001 RT-COMP-001-B ... --seeds 2`.
It must record original initial-state consistency, solvability of both orders, cross-scoring, state restore and out-of-order rejection.

The main metrics are the whole-chain success rate and same-seed A/B pair-solved; the longest correct prefix, failing segment and out-of-order rate are also reported.
For the same policy under test, each segment is executed separately in the same composite scene containing all objects, giving p1, p2, p3,
and the product null hypothesis is p1*p2*p3. The whole chain and single segments use the same action interface, segment budgets and success criteria.
The statistics entry point is `python -m platforms.robotwin.tasks.composition_metrics --input ROWS --output REPORT`;
the input requires A/B whole-chain and three single-segment results for the same policy, scene and seed; missing or duplicate records raise an error.
The reference oracle's solvability results are not a policy's Standard success rate, and do not support claims of a verified baseline or interface gain.

The first round of standard self-checks covers all eight registered items with development seeds `100000/100001`: **16/16 solves passed**,
with no failures or warnings. Raw reports: [desk and handover](tests/evidence/composition/check-desk-handover.json),
[tableware and drawer](tests/evidence/composition/check-tableware-drawer.json).
The checks include reset consistency, a no-op action not succeeding, initial-state validity, solvability and paired-condition discrimination.
The full repo test run is 695 passed, 43 skipped; Ruff lint and format checks pass.
The eight items were reviewed by main on 2026-11-24 and registered as accepted.

The [recording index](tests/evidence/composition/index.json) contains the eight final whole-chain runs and two single-segment controls for the drawer group.
The physical initial-state digests of A/B are identical within each of the four groups; all eight whole chains succeed under their own instruction and fail under the opposite instruction,
and the snapshot-restore checks of all ten recordings pass. Per-file verification of all source packages matches the current implementation.
The two single-segment controls execute drawer storage and side bowl placement respectively, keeping the same full initial state as the whole chain; both goals are completed,
and neither is misjudged as a complete three-segment success. This only proves the reference actions are solvable, and does not replace a policy's single-segment Standard evaluation.

After the standard self-checks, the adapter was extended to save the native component `origin_z` and `stage_success_tag` in snapshots;
the final ten recordings use the extended version, and the version ranges of the original standard checks and the later checks are recorded separately in the index.
After the extension, one more standard self-check was run on RT-COMP-004-B; see the
[follow-up raw report](tests/evidence/composition/check-snapshot-final.json); for exact scope, source and video package digests see the
[verification summary](tests/evidence/composition/validation.json).
The full videos, per-frame states and source packages are not committed to git.

## Reproduction commands

First install per `env/README.md` and set `ROBOTWIN_ROOT`, `ROBOTWIN_PYTHON` and the runtime library path.
Run from the repo root:

```bash
platforms/robotwin/env/run_instruct.sh scripts/check_task.py \
  --platform robotwin --seeds 2 \
  --entry RT-COMP-001 RT-COMP-001-B RT-COMP-002 RT-COMP-002-B \
          RT-COMP-003 RT-COMP-003-B RT-COMP-004 RT-COMP-004-B \
  --output /tmp/robotwin-composition-check

platforms/robotwin/env/run_instruct.sh -m platforms.robotwin.tasks.verify_composition \
  --entry RT-COMP-004 --seed 100000 --output /tmp/robotwin-composition-drawer-A
```

The recording output directory must be new. Artifacts include the MP4, first/last frames, per-frame object states and scores, the actual source ZIP,
source SHA-256, the physical initial-state digest, results for both conditions and the snapshot-restore check.
Specify `--mode wrong-order` to execute the opposite order: the current instruction must fail and the paired instruction must succeed.
Normal A/B recordings also compute both criteria, so the same real trajectory can serve as a positive example and an out-of-order negative example.

`--mode single-stage --stage 0` executes segment 0 alone (numbered by the A order in the table), with the other objects still present.
This is used for same-layout single-segment solvability checks and does not require full three-segment success. Policy baselines should instead use that segment's own instruction
and be computed from the corresponding `composition_stage_i` results; oracle control results under the whole-chain instruction must not be passed off as a policy baseline.
