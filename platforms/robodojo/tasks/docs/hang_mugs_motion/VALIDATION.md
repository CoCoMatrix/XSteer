# hang_mugs_motion validation — 2026-11-20 review revision

## 2026-11-24 grasp-height instruction revision and physical re-validation

The original instruction described only the base task's final state. It now explicitly requires grasping from the raised pedestals and adjusting the grasp height;
runtime, builder, and the dev suite use the same new instruction. Scene, controller, action limit, and success criteria are unchanged.

Seed 0 was re-run using this source snapshot and the original shared `check_task_isaac.py`;
reset / noop non-triviality, repeated reset, the physical reference motion, and the review image all pass.
Report: `<storage>/xsteer/outputs/motion-prompt-20261124/hang-mugs-check/summary.json`; the review image is `review.jpg` in the same directory.
The source snapshot, run inputs, backup of the old acceptance record, and hashes are in `VALIDATION.json`.
The record of the first initialization failing because the current machine lacked the pinned assets is kept in `<storage>/xsteer/outputs/motion-prompt-20261124/check/`;
after adding the assets at the same revision with per-file verification, the run was repeated in a new directory without overwriting the failure report.

This validates the physical solvability of the reference motion under the new instruction; it is not a language-policy evaluation.
The final-state check does not separately check the grasp-height trajectory, so this cannot be used to claim that language-conditioned motion following has been validated separately.
The historical action counts and videos below keep their original run provenance; videos were not re-recorded this time.

## Regression after the Composition articulated-object snapshot extension

The shared `snapshot.py` now also saves joint states and drive targets. This task's scene, controller, instruction, and criteria are unchanged. The original physical solver was re-accepted by the shared checker on `code_v14` (seed 0); the report is the current `shared_check` in `VALIDATION.json`. The original videos and their source provenance are kept as-is; this round does not present old videos as new recordings.

## 2026-11-20 new acceptance after single-file consolidation

The task-specific scene, expert, and success check have been merged into `hang_mugs_motion.py`; only the Motion run entry point is kept.
The actual shared checker was re-run and passed: `hang_mugs_motion_check_02`.
New report root: `<storage>/xsteer/motion_cleanup/20261120_single_file_01/outputs/`; source snapshot `code_single_file_v2`.
The recordings and action counts below are still the earlier Motion physical records; videos were not re-recorded this time. The new checker's review image and summary are in `VALIDATION.json`; the old acceptance record is fully preserved in `backup/before.tar.gz`.

Current height: **0.035 m**. Task ID and prompt are unchanged.

| Trial | Native success | Actions / budget |
|---|---|---|
| `hang_mugs_native_rimneg150_01` — original scene | true | 768 / 800 |
| `hang_mugs_height035_frozen_01` — exact original actions after raising mugs | false | 768 / 800 |
| `hang_mugs_height035_rimneg150_01` — recomputed grasps and motion | true | 767 / 800 |

The two reference action arrays match exactly (SHA-256 `549e04f049edb091d2ef9c0eda81242b806e5add9e814c4a5d3a3cb2ccf3c022`).
All 16 final native conditions pass for the new successful rollout. Each planned grasp TCP z increases by approximately 0.035 m.
The reset audit passes: original mug x/y/orientation, rack, robots, cameras and native configs are preserved; only the declared mug z offsets and three static pedestals are added.

Shared `check_task_isaac` also passes seed 0 in `hang_mugs_height035_check_01`, using the extracted task-local expert in code revision v6. It uses physical robot actions, not an object-state fixture. The displayed physical video was recorded earlier with the same -150° middle-mug reference option in the shared v101 expert; its original source hashes are retained in result.json. These two code snapshots are recorded separately.

Canonical root: `<storage>/xsteer/motion_review/20261120_revision_02/`.
Trial outputs are under `outputs/`; the fixed-action comparison and reset audit are under `analysis/`. No original shared assets, native rewards, action limits or Git history were modified. This is one development layout and one fixed-action counterexample, not a general OOD or policy-success claim.

## Historical 0.025 m validation (superseded configuration)


Status: **complete physical success and shared checker pass (seed 0)**.

## Measured evidence

- `outputs/hang_mugs_motion_v50`: **766/800 actions**, all 16 native conditions pass. All three original mugs hang on the original rack; both arms return home.
- Successful assignment: mug1 to native support 5, mug0 to support 1, mug2 to support 0. The task does not assign particular hooks; rack geometry and target semantics remain unchanged.
- The middle mug is gripped on the rim opposite its handle (180 degrees in the mug frame). It is cleared first, then the remaining mugs are placed. The gripper withdraws along its approach axis after release.
- Native axis checks compare against support frame 0, while position checks permit multiple supports. Earlier physically hanging poses on support 2 failed that unchanged orientation check; they are retained as failed trials.
- `outputs/scene_comparisons_v21/hang_mugs.json` passes reset/config integrity: initial mug z +0.025 m and three static pedestals are the only scene edits.
- `outputs/hang_mugs_check_v53/summary.json`: shared `check_task_isaac` passes seed 0; its `review.jpg` records the acceptance scene.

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
| `robodojo-motion-hang-mugs` | `[0]` | `[0]` | `[]` | Passed shared acceptance | Not applicable: no mutually exclusive group |

The full entry, original summary, review image, and result hashes are in [VALIDATION.json](VALIDATION.json).
Consolidated evidence package: `<storage>/xsteer/motion_batch/20261120_integration_01/submissions/hang_mugs_motion/`. The SHA-256 of the code that was run is written to the JSON; `evidence/provenance/` in the package separates the historical execution source from this consolidation's source.
Batch-wide CPU and structure checks are in the [integration index](../MOTION_INTEGRATION.md). The exact entry IDs for reproducing the checker are in the task card; all seeds are `[0]`, not expanded to the two seeds used by semantic tasks.
