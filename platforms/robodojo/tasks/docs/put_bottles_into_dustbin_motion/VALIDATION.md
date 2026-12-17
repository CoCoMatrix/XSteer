# put_bottles_into_dustbin_motion validation

## Regression after the Composition articulated-object snapshot extension

The shared `snapshot.py` now also saves joint states and drive targets. This task's scene, controller, instruction and success criteria are unchanged. The original physical solver was re-accepted with the shared checker on `code_v14` (seed 0); the report is the current `shared_check` in `VALIDATION.json`. The original videos and their source provenance are kept as-is; this round does not pass off old videos as new recordings.

## 2026-11-20 re-acceptance after single-file consolidation

The task-specific scene, expert and success check have been merged into `put_bottles_into_dustbin_motion.py`; only the Motion run entry point is kept.
The shared checker was actually re-run and passed: `put_bottles_into_dustbin_motion_check_02`, `put_bottles_into_dustbin_motion_check_02`.
New report root: `<storage>/xsteer/motion_cleanup/20261120_single_file_01/outputs/`; source snapshot `code_single_file_v2`.
The recordings and action counts below are still the earlier Motion physical records; no videos were re-recorded this time. The new checker's review image and summary are in `VALIDATION.json`; the old acceptance records are fully preserved in `backup/before.tar.gz`.

Status: **upper and lower physical rollouts and shared acceptance pass**.

## Measured progress

- `outputs/put_bottles_into_dustbin_upper_v67`: **679/700 actions**, all four native disposal checks, both-arm home and all four upper first-grasp conditions pass. First-grasp fractions are 0.6007, 0.5995, 0.6002 and 0.6007 for bottle3/0/2/1. Three physical right-to-left handovers pass retention probes.
- The reference preserves the successful first two pickups, overlaps the cleared donor's return with receiver work, and reduces stationary waits. Native planner time parameterization and task budget are unchanged. These verified options became defaults in v69.
- `outputs/put_bottles_into_dustbin_lower_v84`: **681/700 actions**, all four native disposal checks, both-arm home and all four lower first-grasp conditions pass. First-grasp fractions for bottle3/0/2/1 are 0.2787, 0.2684, 0.2799 and 0.2801. All three right-to-left handovers pass physical retention checks.
- The lying bottle is picked in its original orientation, turned upright in the donor hand, and handed over at the upper body. The donor withdraws before returning home; independent empty-arm return overlaps the next pickup. No object pose setting, attachments, physics changes or task budget extension are used.
- `outputs/bottles_upper_check_v69/summary.json` and `outputs/bottles_lower_check_v84/summary.json`: both shared checks pass seed 0. Each solved snapshot passes its own goal and is rejected after restoration under the opposite half; both cross-condition directions are covered.

`outputs/scene_comparisons_v21/put_bottles_into_dustbin.json` passes reset/config integrity with the declared pedestal/obstacle only. This proves scene preservation, not robot completion. Current control refinements and all failed attempts remain under the canonical evidence root. Both completed shared checker reports are listed above; the organized records below link their exact hashes.

## Environment and provenance

- XSteer baseline: `a85fd84d11bea795e784f35eae6777b3ca42cde5`, original experiment base; user later synchronized local `robodojo` to `d7ef776` and restored task increments. Conflict resolution retains the upstream Semantic tasks; no commit/push by this task.
- RoboDojo: `fbfbbcb3801397fa00dcffaef3ca64d97c3fe76f`; assets `1127bda94f172d757386945af3eb3a6754d1a4e6`.
- Python 3.11.16, Isaac Sim 5.1, RTX PRO 5000 72 GB. Only official eval layout set 0 / index 0.
- Canonical evidence root: `<storage>/xsteer/motion_batch/20261119_batch_01/`.
- Every trial uses a versioned `code_snapshots/code_vN.tar.gz`, unique output folder and log; `archive_manifest.json` hashes the archived artifacts.
- Each `outputs/<attempt>/` contains `entry.json`, `result.json`, `native_settings.json`, `added_geometry.json`, `initial.png`, `final.png`, `head.mp4`, `actions.npy` and `trajectory.npz` when available. Videos are `robot_rollout`, never state fixtures.

## Integrity and limits

Original shared assets are read-only. Scene comparison checks original labels, object poses, robot joint/TCP state, cameras, native configs and real static CollisionAPI geometry. Height changes alone are removed from the comparison; physics, xy and yaw changes are not allowed.

CPU checks on the final implementation: **236 passed, 17 skipped** (`cpu_tests_v101.log`). Skips require optional simulator/data dependencies and do not count as successful physics tests. Shared adapter, snapshot and checker are reused; simulator evidence is listed separately above.

No learned-policy score, multi-seed success rate, held-out/OOD distribution coverage or real-robot success is claimed. Preserved failures are part of this development record.

## d7ef776 template integration record (2026-11-20)

The current baseline is `d7ef776b96a2a1e458021116096a4ff0a4cfb11d` plus uncommitted Motion increments. Added: a fixed layout copy, a source manifest, a standalone builder, CPU preflight and a per-task delivery package; the scene, controller, success check and entry values remain at the validated version.
This consolidation did not re-run any GPU jobs; the table below cites the archived physical acceptance and does not present the consolidation date as the run date.

| entry | seeds | solved | failures | reset / noop | counterfactual |
|---|---|---|---|---|---|
| `robodojo-motion-bottle-grasp-upper` | `[0]` | `[0]` | `[]` | Passed shared acceptance | Opposite goal rejected in both directions |
| `robodojo-motion-bottle-grasp-lower` | `[0]` | `[0]` | `[]` | Passed shared acceptance | Opposite goal rejected in both directions |

The full entry, original summary, review image and result hashes are in [VALIDATION.json](VALIDATION.json).
Consolidated evidence package: `<storage>/xsteer/motion_batch/20261120_integration_01/submissions/put_bottles_into_dustbin_motion/`. The run-code SHA-256 is written to the JSON; the package's `evidence/provenance/` separates the historical execution source from this consolidation's source.
Batch-wide CPU and structural checks are in the [integration index](../MOTION_INTEGRATION.md). The exact entry IDs for reproducing the checker are in the task card; the full seeds are all `[0]` and are not expanded to the two seeds used by Semantic tasks.
