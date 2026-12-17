# stack_bowls_spatial validation record

Date: 2026-11-22. Machine <gpu-host> (RTX PRO 5000 72GB, driver 580.126.09), Python 3.11.16, Isaac Sim 5.1.0.0.
The development baseline was `robodojo/instruct` `04bd48b`; at commit time it was rebased onto `b4d5e49`. The validated code matches workspace `b15bec6` (apart from `snapshot.py` used by make_toast_spatial, the Spatial source is unchanged after moving to the new baseline). SHA-256 hashes of each source file (the ruff-formatted versions, i.e., the code check_task actually ran) are in the archived `provenance/source_sha256.txt`.
RoboDojo `fbfbbcb3`, with platform patches applied; asset revision `1127bda9`.

## Official check

All 6 Spatial tasks were run together with the unmodified `tools/check_task_isaac.py`, using the seeds declared by each entry (no `--seeds`):

| entry | seeds | solved | failures | reset / noop | counterfactual |
|---|---|---|---|---|---|
| `robodojo-spatial-stack-bowls-a` | 0, 1 | 0, 1 | none | pass | judged failure under B, pass |
| `robodojo-spatial-stack-bowls-b` | 0, 1 | 0, 1 | none | pass | judged failure under A, pass |

Batch summary `passed=true`; the wrapper reported `TASK_CHECK_VERIFIED passed=True child_exit=0`. The review images (initial and final states) were inspected manually.

## Quick checks

- Ruff check and format check both pass.
- `pytest` (workspace based on `b4d5e49` with Spatial and Rebind merged): 396 passed / 19 skipped / 1 failed. The only failure, `test_motion_candidates::test_added_geometry_is_static_and_idempotent`, already fails on the pre-change baseline; all 7 Spatial tests pass. These are local results, not CI.
- `build_suite`: 51 robodojo dev entries in total (semantic 11, motion 9, composition 7, spatial 12, rebind 12); spatial consists of 6 A/B pairs, each entry with seeds [0, 1].

## Issues encountered in this task

- `create_eval_env` wraps the task class in another layer, so `type(self).__name__` does not return the task name. The mixin was changed to look up the `*_spatial` class and its parent task class in the MRO.

## Evidence and limits

Archive location: `<workspace>/experiments/xsteer-robodojo-spatial-20261122/`, including `evidence/check_task/{summary.json, review.jpg, run.log}`, `evidence/review_crops/`, `provenance/`, and `MANIFEST.sha256`.

Not done: robot pick-and-place reachability, policy pilot, OOD validity, held-out seeds, annotation production, videos.
