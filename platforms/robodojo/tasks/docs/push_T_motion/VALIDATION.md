# push_T_motion validation

## Regression after the Composition articulated-object snapshot extension

The shared `snapshot.py` now also saves joint states and drive targets. This task's scene, controller, instruction and success criteria are unchanged. The original physical solver was re-accepted with the shared checker on `code_v14` (seed 0); the report is the current `shared_check` in `VALIDATION.json`. The original videos and their source provenance are kept as-is; this round does not pass off old videos as new recordings.

## 2026-11-20 re-acceptance after single-file consolidation

The task-specific scene, expert and success check have been merged into `push_T_motion.py`; only the Motion run entry point is kept.
The shared checker was actually re-run and passed: `push_T_motion_check_02`.
New report root: `<storage>/xsteer/motion_cleanup/20261120_single_file_01/outputs/`; source snapshot `code_single_file_v2`.
The recordings and action counts below are still the earlier Motion physical records; no videos were re-recorded this time. The new checker's review image and summary are in `VALIDATION.json`; the old acceptance records are fully preserved in `backup/before.tar.gz`.

Status: **complete physical success, shared checker pass, and paired negative control**.

## Measured evidence

- `outputs/push_T_motion_v47`: **515/600 actions**, native xy, yaw and home checks all pass. The original no-lift query remains active.
- Coarse transport pushes around the wall. Final alignment opens the native gripper and uses only the leading finger as a planar pusher; this reduces the undesired torque of simultaneous two-finger contact.
- `outputs/scene_comparisons_v21/push_T.json`: all original scene settings/poses retained; only the declared static wall is added.
- Earlier horizontal-finger candidates failed IK; dual-finger candidates failed precision or budget. Those failed attempts remain archived.
- `outputs/push_T_check_v51/summary.json`: shared checker passes seed 0.
- `outputs/push_T_base_physical_v51`: original no-wall task succeeds in 208 actions. Replaying those identical actions with the wall (`outputs/push_T_frozen_v56`) fails both pose conditions. The replanned 515-action motion succeeds.
- Maximum measured block rise in the successful motion is 0.0433 mm; this remains planar pushing.
- This is one physical layout-0 demonstration, not a success-rate estimate.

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
| `robodojo-motion-push-T` | `[0]` | `[0]` | `[]` | Passed shared acceptance | N/A: no mutually exclusive group |

The full entry, original summary, review image and result hashes are in [VALIDATION.json](VALIDATION.json).
Consolidated evidence package: `<storage>/xsteer/motion_batch/20261120_integration_01/submissions/push_T_motion/`. The run-code SHA-256 is written to the JSON; the package's `evidence/provenance/` separates the historical execution source from this consolidation's source.
Batch-wide CPU and structural checks are in the [integration index](../MOTION_INTEGRATION.md). The exact entry IDs for reproducing the checker are in the task card; the full seeds are all `[0]` and are not expanded to the two seeds used by Semantic tasks.
