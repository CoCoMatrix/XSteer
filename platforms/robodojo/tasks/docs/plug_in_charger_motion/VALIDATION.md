# plug_in_charger_motion — approved layout and bimanual revision

## Regression after the Composition articulated-object snapshot extension

The shared `snapshot.py` now also saves joint states and drive targets. This task's scene, controller, instruction and success criteria are unchanged. The original physical solver was re-accepted with the shared checker on `code_v14` (seed 0); the report is the current `shared_check` in `VALIDATION.json`. The original videos and their source provenance are kept as-is; this round does not pass off old videos as new recordings.

## 2026-11-20 re-acceptance after single-file consolidation

The task-specific scene, expert and success check have been merged into `plug_in_charger_motion.py`; only the Motion run entry point is kept.
The shared checker was actually re-run and passed: `check_gpu0_01`.
New report root: `<storage>/xsteer/motion_cleanup/20261120_single_file_01/outputs/`; source snapshot `code_single_file_v2`.
The recordings and action counts below are still the earlier Motion physical records; no videos were re-recorded this time. The new checker's review image and summary are in `VALIDATION.json`; the old acceptance records are fully preserved in `backup/before.tar.gz`.

Official **plug_in_charger_1.json**, unchanged bytes; pilot seed 0. Right hand picks up the charger, transfers it to the left, and the left hand inserts it into the original socket. Task ID remains `plug_in_charger_motion`.

| Run | Native success | Actions / original budget |
|---|---|---|
| `charger_layout1_native_07`, obstacle disabled | true | 378 / 400 |
| `charger_layout1_h24_frozen_01`, identical actions with obstacle | false | 378 / 400 |
| `charger_layout1_h24_01`, replanned with obstacle | true | 395 / 400 |

The fixed obstacle is **1.5 x 8 x 24 cm**, center xy=(0.19,-0.25) m, on the original table. The initial objects and all original robot/camera/physics settings match the paired reference. Native and frozen action arrays are identical (SHA-256 `d03854c55052c7a4e8af584aee4a5204b2da9cfc65044cfa56e8fd9f0a315587`). Both successful executions verify right-to-left transfer by releasing the donor and lifting with the receiver, without teleportation or attachments.

The earlier 18cm obstacle did not block the successful baseline (`charger_layout1_frozen_01` succeeded); it is retained as an ineffective design trial. The current 24cm obstacle requires a changed physical trajectory for this reference. This is not a whole-scene zero-contact guarantee or a policy success-rate claim.

`charger_layout1_h24_check_01` passes the shared seed-0 checker. Physical triplet: code v18 with explicit height 0.24; checker: v21 with 0.24 as the default. The official 400-action limit and native reward are unchanged.

Evidence: `<storage>/xsteer/motion_review/20261120_revision_02/outputs/`, plus `analysis/charger_scene_comparison.json` and `analysis/charger_h24_contrast.json`. Original shared assets were not changed.

## Historical layout-0 single-arm reference — superseded

# plug_in_charger_motion validation

Status: **current geometry and physical route validated; shared checker passes seed 0**.

## Accepted and rejected evidence

- Native scene reference `outputs/plug_in_charger_base_physical_v7`: success in 237/400 actions.
- Old narrow wall: new route and frozen native actions both succeeded; rejected as a forced-motion configuration.
- `outputs/plug_in_charger_motion_v14`: native success in 254 actions; `plug_in_charger_frozen_v14` failed. Shared checker `plug_in_charger_check_v19` passed. **This geometry is rejected**: `scene_comparisons_v21/plug_in_charger.json` detected initial robot collision and about 2 cm TCP displacement. Task success/checker pass does not override this scene-integrity failure.
- Current wall center xy=(-0.19,-0.25) m, dimensions=(0.015,0.08,0.18) m: `outputs/scene_comparisons_v23/plug_in_charger.json` passed with original robot, camera and object reset state preserved exactly.
- `plug_in_charger_frozen_v23`: original 237-action reference fails with the current wall. `plug_in_charger_motion_v23` overhead approach failed IK at action 102; this failed attempt is retained.
- `outputs/charger_native_geometry_v23/native_robot_geometry.json` records read-only native robot model geometry; the old wall overlapped an open finger, the current location clears it in that model. Physical reset comparison is the stronger evidence.

- Accepted `outputs/plug_in_charger_motion_v27`: **247/400 actions, native success**. Its first **78 actions exactly equal** the 237-action no-obstacle reference, including the complete pickup. Only the subsequent route changes.
- `outputs/scene_comparisons_v28/plug_in_charger.json`: accepted run passes scene preservation; `charger_pair.json` records native success / frozen failure / replanned success.
- `outputs/plug_in_charger_check_v28/summary.json`: shared `check_task` **passed**, seed 0; `review.jpg` inspected.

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
| `robodojo-motion-plug-in-charger` | `[0]` | `[0]` | `[]` | Passed shared acceptance | N/A: no mutually exclusive group |

The full entry, original summary, review image and result hashes are in [VALIDATION.json](VALIDATION.json).
Consolidated evidence package: `<storage>/xsteer/motion_batch/20261120_integration_01/submissions/plug_in_charger_motion/`. The run-code SHA-256 is written to the JSON; the package's `evidence/provenance/` separates the historical execution source from this consolidation's source.
Batch-wide CPU and structural checks are in the [integration index](../MOTION_INTEGRATION.md). The exact entry IDs for reproducing the checker are in the task card; the full seeds are all `[0]` and are not expanded to the two seeds used by Semantic tasks.
