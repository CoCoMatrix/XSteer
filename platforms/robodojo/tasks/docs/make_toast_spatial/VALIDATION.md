# make_toast_spatial validation record

Date: 2026-11-22. Machine <gpu-host> (RTX PRO 5000 72GB, driver 580.126.09), Python 3.11.16, Isaac Sim 5.1.0.0.
The development baseline is `robodojo/instruct` `04bd48b`; at commit time it was rebased onto `b4d5e49`. The validated code matches working tree `b15bec6` (apart from the `snapshot.py` used by make_toast_spatial, the Spatial source is unchanged after moving to the new baseline); the SHA-256 of each source file (the ruff-formatted version, i.e., the code check_task actually ran) is in the archived `provenance/source_sha256.txt`.
RoboDojo `fbfbbcb3`, with platform patches applied; asset revision `1127bda9`.

## Formal check

The 6 Spatial tasks were run together with the unmodified `tools/check_task_isaac.py`, using the seeds declared by each entry (no `--seeds`):

| entry | seeds | solved | failures | reset / noop | counterfactual |
|---|---|---|---|---|---|
| `robodojo-spatial-make-toast-a` | 0, 1 | 0, 1 | None | Passed | Fails when judged as B, passed |
| `robodojo-spatial-make-toast-b` | 0, 1 | 0, 1 | None | Passed | Fails when judged as A, passed |

The whole-batch summary is `passed=true`, and the wrapper reports `TASK_CHECK_VERIFIED passed=True child_exit=0`. The review images (initial and final states) were inspected manually.

## Quick checks

- Ruff check and format check both pass.
- `pytest` (working tree based on `b4d5e49` with Spatial and Rebind merged): 396 passed / 19 skipped / 1 failed. The only failure, `test_motion_candidates::test_added_geometry_is_static_and_idempotent`, already fails on the baseline before the changes; all 7 Spatial tests pass. These are local run results, not CI.
- `build_suite`: robodojo dev has 51 entries in total (semantic 11, motion 9, composition 7, spatial 12, rebind 12); spatial is 6 A/B groups, each entry with seeds [0, 1].

## Issues encountered in this task

- The original snapshot did not support Articulation, so the "distinguishable" step errored out directly. During development, a self-written articulation support passed A/B × 2 seeds; before commit, it was replaced with the existing implementation on instruct, and this task's check_task was rerun on top of it (results in "Pre-commit recheck" below).

## Evidence and boundaries

Archive location: `<workspace>/experiments/xsteer-robodojo-spatial-20261122/`, including `evidence/check_task/{summary.json, review.jpg, run.log}`, `evidence/review_crops/`, `provenance/`, and `MANIFEST.sha256`.

Not done: robot pick-and-place reachability, policy pilot, OOD validity, held-out seeds, annotation production, videos.

## Pre-commit recheck (instruct `b4d5e49` snapshot)

At commit time, the existing articulation snapshot on instruct (`snapshot.py` SHA-256 `d6165b68…`) was adopted, and this task was rerun on <gpu-host>:
A/B each with seeds 0, 1, `summary.json` `passed=true`, no failures, "distinguishable" passed;
the wrapper reports `TASK_CHECK_VERIFIED passed=True child_exit=0`.
Evidence is in `evidence/check_task_make_toast_b4d5e49/` in the archive directory.
