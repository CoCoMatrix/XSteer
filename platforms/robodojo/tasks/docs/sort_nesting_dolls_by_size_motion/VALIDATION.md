# sort_nesting_dolls_by_size_motion — centered reference revision

## 2026-11-24 grasp-height instruction revision and physical re-validation

The original instruction described only the base task's final state. It now explicitly asks the robot to pick from the raised pedestals and adjust its grasping height;
runtime, builder and dev suite use the same new instruction. The scene, controller, action limit and success criterion are unchanged.

Seed 0 was re-run with this round's source snapshot and the original shared `check_task_isaac.py`;
reset / noop nontriviality, repeated reset, the physical reference motion and the review image all pass.
Report: `<storage>/xsteer/outputs/motion-prompt-20261124/dolls-check/summary.json`; the review image is `review.jpg` in the same directory.
The source snapshot, execution inputs, backup of the previous acceptance record, and hashes are in `VALIDATION.json`.
The record of the first initialization, which failed because the current machine was missing pinned assets, is kept in `<storage>/xsteer/outputs/motion-prompt-20261124/check/`;
after adding the same-revision assets with per-file verification, the run was repeated in a new directory, without overwriting the failure report.

What is validated here is the physical solvability of the reference motion under the new instruction, not a language-policy evaluation.
The final-state criterion does not separately check the grasp-height trajectory, so this cannot be used to claim that language-conditioned motion following has been validated on its own.
The historical action counts and videos below keep their original run provenance; no videos were re-recorded this time.

## Regression after the Composition articulated-object snapshot extension

The shared `snapshot.py` now also saves joint states and drive targets. This task's scene, controller, instruction and criterion are unchanged. The original physical solver was re-accepted with the shared checker on `code_v14` (seed 0); the report is the current `shared_check` in `VALIDATION.json`. The original videos and their source provenance are kept as-is; this round does not pass off old videos as new recordings.

## 2026-11-20 re-acceptance after single-file consolidation

The task-specific scene, expert and criterion have been merged into `sort_nesting_dolls_by_size_motion.py`; only the Motion run entry point is kept.
The actual shared checker was re-run and passed: `sort_nesting_dolls_by_size_motion_check_02`.
New report root: `<storage>/xsteer/motion_cleanup/20261120_single_file_01/outputs/`; source snapshot `code_single_file_v2`.
The recordings and action counts below are still the earlier Motion physical records; no videos were re-recorded this time. The new checker's review image and summary are in `VALIDATION.json`; the old acceptance record is fully preserved in `backup/before.tar.gz`.

**989 / 1050 actions, native success and shared checker pass, seed 0.**

`dolls_centered_wide_02` places all five original objects from smallest to largest at approximately x=[-0.32,-0.16,0,0.16,0.32], y=-0.32 m. Measured row midpoint x=0.000968 m, y spread=0.001499 m; all five tilt angles are below 0.4 degrees. The prior side-shifted reference has been superseded.

The full initial settings SHA is unchanged: `79d91a5483e5b0821c537a281ab53e37045b60f3ed846312b8332ce9c7155728`. Original object poses, robot state, camera settings, physics and the five 1.5cm pedestals match exactly. Only reference robot actions and the permitted final row placement changed; native reward was not modified. It does not require centering of arbitrary evaluated policies.

`dolls_centered_check_01` passes repeated reset, reset/noop nontriviality, physical solve and review capture. Physical run: code v18; shared checker: v19 with identical doll runtime dependencies.

Evidence root: `<storage>/xsteer/motion_review/20261120_revision_02/`, under `outputs/` and `analysis/`. Early trials that tipped dolls, exceeded the budget or encountered an IK limit remain archived. No shared assets or Git history were modified. This remains one development layout, not a policy or OOD success-rate claim.

## Historical side-shifted reference

# sort_nesting_dolls_by_size_motion validation

Status: **complete physical success and shared checker pass, seed 0**.

## Measured result

- `outputs/sort_nesting_dolls_by_size_motion_v31`: **1006/1050 actions**, all 11 official checks pass. All five dolls are upright and ordered in a row; arms return home.
- The largest doll is placed on the table by the left arm and physically regrasped by the right arm. No object state is written; the native task does not require direct hand-to-hand transfer.
- `outputs/dolls_check_v36/summary.json`: shared `check_task` **passed**, seed 0.
- `outputs/scene_comparisons_v21/sort_nesting_dolls_by_size.json`: reset/config preservation passes; only initial doll z (+0.015 m) and static pedestals differ.
- Earlier direct-handover failures remain in the archive. No multi-seed rate is inferred from this one layout.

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

The current baseline is `d7ef776b96a2a1e458021116096a4ff0a4cfb11d` plus uncommitted Motion increments. Added: a pinned layout copy, a source manifest, a standalone builder, a CPU preflight and per-task delivery packages; the scene, controller, success criterion and entry values remain at the validated version.
This consolidation did not re-run anything on GPU; the table below cites the archived physical acceptance and does not pass off the consolidation date as the run date.

| entry | seeds | solved | failures | reset / noop | counterfactual |
|---|---|---|---|---|---|
| `robodojo-motion-sort-nesting-dolls-by-size` | `[0]` | `[0]` | `[]` | passed shared acceptance | N/A: no mutually exclusive group |

The full entry, raw summary, review image and result hashes are in [VALIDATION.json](VALIDATION.json).
Consolidated evidence package: `<storage>/xsteer/motion_batch/20261120_integration_01/submissions/sort_nesting_dolls_by_size_motion/`. Run-code SHA-256 values are written to the JSON; `evidence/provenance/` inside the package separates the historical execution source from this consolidation's source.
Batch-wide CPU and structural checks are in the [integration index](../MOTION_INTEGRATION.md). The exact entry IDs for reproducing the checker are in the task card; all seeds are `[0]` and are not expanded to the two seeds used by semantic tasks.
