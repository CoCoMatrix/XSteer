# fill_pen_holder_spatial Validation Record

Date: 2026-11-22. Machine <gpu-host> (RTX PRO 5000 72GB, driver 580.126.09), Python 3.11.16, Isaac Sim 5.1.0.0.
The development baseline is `robodojo/instruct` `04bd48b`, rebased onto `b4d5e49` at commit time. The validated code matches workspace `b15bec6` (apart from `snapshot.py` used by make_toast_spatial, the Spatial source is unchanged after rebasing onto the new baseline); the SHA-256 of each source file (the ruff-formatted version, i.e. the code check_task actually ran) is in the archived `provenance/source_sha256.txt`.
RoboDojo `fbfbbcb3`, with platform patches applied; asset revision `1127bda9`.

## Official Check

All 6 Spatial tasks were run together, using the unmodified `tools/check_task_isaac.py`, with the seeds declared by each entry (no `--seeds`):

| entry | seeds | solved | failures | reset / noop | counterfactual |
|---|---|---|---|---|---|
| `robodojo-spatial-fill-pen-holder-a` | 0, 1 | 0, 1 | None | Pass | Fails when judged as B, pass |
| `robodojo-spatial-fill-pen-holder-b` | 0, 1 | 0, 1 | None | Pass | Fails when judged as A, pass |

Whole-batch summary `passed=true`; the wrapper reports `TASK_CHECK_VERIFIED passed=True child_exit=0`. The review images (initial and final states) were inspected manually.

## Quick Checks

- Ruff check and format check both pass.
- `pytest` (on the workspace based on `b4d5e49` with Spatial and Rebind merged): 396 passed / 19 skipped / 1 failed. The single failure, `test_motion_candidates::test_added_geometry_is_static_and_idempotent`, already failed on the baseline before the changes; all 7 Spatial tests pass. These are local run results, not CI.
- `build_suite`: robodojo dev has 51 entries in total (semantic 11, motion 9, composition 7, spatial 12, rebind 12); spatial is 6 A/B pairs, each entry with seeds [0, 1].

## Issues Encountered in This Task

- The initial per-pen check also included the `[2]` tilt check, making it stricter than the parent task's success criterion; as a result, there were cases where the native criterion had already succeeded but the order check failed to record the last pen. It was changed to use only the three checks from run_reward.
- The first solve fixed slots by label, and in entry A the later-placed highlighter collided with the earlier one; after changing to assign slots within the same row by placement order, both A and B pass.

## Evidence and Boundaries

Archive location: `<workspace>/experiments/xsteer-robodojo-spatial-20261122/`, including `evidence/check_task/{summary.json, review.jpg, run.log}`, `evidence/review_crops/`, `provenance/`, and `MANIFEST.sha256`.

Not done: robot pick-and-place reachability, policy pilot, OOD validity, held-out seeds, annotation production, video.
