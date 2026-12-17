# insert_key_motion — approved layout and bimanual revision

## Regression after the Composition articulated-object snapshot extension

The shared `snapshot.py` now also saves joint states and drive targets. This task's scene, controller, instruction, and criteria are unchanged. The original physical solver was re-accepted by the shared checker on `code_v14` (seed 0); the report is the current `shared_check` in `VALIDATION.json`. The original videos and their source provenance are kept as-is; this round does not present old videos as new recordings.

## 2026-11-20 new acceptance after single-file consolidation

The task-specific scene, expert, and success check have been merged into `insert_key_motion.py`; only the Motion run entry point is kept.
The actual shared checker was re-run and passed: `check_gpu0_01`.
New report root: `<storage>/xsteer/motion_cleanup/20261120_single_file_01/outputs/`; source snapshot `code_single_file_v2`.
The recordings and action counts below are still the earlier Motion physical records; videos were not re-recorded this time. The new checker's review image and summary are in `VALIDATION.json`; the old acceptance record is fully preserved in `backup/before.tar.gz`.

Official **insert_key_1.json**, unchanged bytes; pilot seed 0. Right hand picks up the key and transfers it to the left hand, which inserts and turns it. Task ID remains `insert_key_motion`.

| Run | Native success | Actions / original budget |
|---|---|---|
| `key_layout1_native_10`, obstacle disabled | true | 273 / 300 |
| `key_layout1_frozen_01`, identical actions with obstacle | false | 273 / 300 |
| `key_layout1_obstacle_01`, replanned with obstacle | true | 288 / 300 |

The fixed obstacle is **1.5 x 6 x 18 cm**, center xy=(0.04,-0.28) m, on the original table. Reset objects, robot, camera and physics match the paired reference. Native and frozen actions are identical (SHA-256 `c40a64a7fc9bf8d627a14a3ba30c5dfc1f5cfe5a97a87a53d64815cde3c9e18c`). The first 77 pickup/presentation actions also match between native and replanned execution. The key path changes by a symmetric nearest-path maximum of approximately 10.5 cm.

Both successful executions verify right-to-left transfer after donor release. The receiving fingers pinch the head at local z=0.006 m; the earlier edge grip slipped during turning. The successful reference did not change object friction, geometry, mass, solver constraints or reward. All failed exploratory runs are retained.

`key_layout1_check_01` passes the shared seed-0 checker. Native reference: code v21 with explicit receiver_grasp_z=0.006. Obstacle/frozen/checker: v22, with this parameter as the default. The original 300-action limit is unchanged.

Evidence: `<storage>/xsteer/motion_review/20261120_revision_02/outputs/`, plus `analysis/key_scene_comparison.json` and `analysis/key_contrast.json`. Native reward checks insertion and turn; the transfer diagnostic is reference evidence, not an additional policy success predicate. This is one pilot layout, not a policy score or a global collision-free guarantee.

## Historical layout-0 left-to-right reference — superseded

# insert_key_motion validation

Status: **physical completion, obstacle contrast and final default shared acceptance pass**.

## Measured results

| Scene / execution | Result | Actions |
|---|---|---:|
| `outputs/insert_key_base_v89`, original scene | native success | 266/300 |
| `outputs/insert_key_frozen_v95_h18`, same actions with obstacle | native failure | 266/300 |
| `outputs/insert_key_motion_v99_depth70`, revised trajectory | native success; real handover verified | 286/300 |

The accepted divider has xy=(-0.04,-0.28) m and L/W/H=(0.015,0.06,0.18) m. All three runs have identical first 75 pickup actions and key poses; the frozen trajectory first diverges by more than 1 mm at action index 82, during transport. `outputs/key_comparison_v101.json` records the comparison. The maximum symmetric nearest-path distance during transport is 0.10184 m; this is a geometric path metric, not a time-aligned error.

The left donor keeps the key flat, raises it above the wall, and transfers it to the right receiver. The handover xy stays at the successful native-reference location and its height increases by 4 cm. Staged slot approach and a 1 cm deeper reference insertion allow turning without changing any native position, depth, uprightness or rotation predicate. The solver emits robot actions only; there are no attachments, object pose setters or budget extensions.

The successful parameters became the defaults in `code_snapshots/code_v101.tar.gz`; `outputs/key_check_v101/summary.json` passes seed 0, including repeated reset, initial/no-op negatives and the physical solver. `outputs/scene_comparisons_v101/insert_key.json` passes, with no differences beyond task identity and the added real static collider.

The earlier v78 obstacle configuration completed physically but affected initial pickup; it is rejected as the final obstacle design. All earlier failed controls and alternative successful refinements remain archived. They are not substituted for the accepted comparison above.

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

The current baseline is `d7ef776b96a2a1e458021116096a4ff0a4cfb11d` plus uncommitted Motion increments. Added a fixed layout copy, source manifest, standalone builder, CPU preflight, and per-task delivery package; scene, controller, success check, and entry values remain the validated version.
This consolidation did not re-run the GPU; the table below cites the archived physical acceptance and does not present the consolidation date as the run date.

| entry | seeds | solved | failures | reset / noop | counterfactual |
|---|---|---|---|---|---|
| `robodojo-motion-insert-key` | `[0]` | `[0]` | `[]` | Passed shared acceptance | Not applicable: no mutually exclusive group |

The full entry, original summary, review image, and result hashes are in [VALIDATION.json](VALIDATION.json).
Consolidated evidence package: `<storage>/xsteer/motion_batch/20261120_integration_01/submissions/insert_key_motion/`. The SHA-256 of the code that was run is written to the JSON; `evidence/provenance/` in the package separates the historical execution source from this consolidation's source.
Batch-wide CPU and structure checks are in the [integration index](../MOTION_INTEGRATION.md). The exact entry IDs for reproducing the checker are in the task card; all seeds are `[0]`, not expanded to the two seeds used by semantic tasks.
