# deposit_coin_motion — review revision 02

## Regression After the Composition Articulated-Object Snapshot Extension

The shared `snapshot.py` added saving of joint states and drive targets. This task's scene, controller, instruction, and success criteria are unchanged. The original physics solver was re-accepted with the shared checker on `code_v14` (seed 0); see the current `shared_check` in `VALIDATION.json` for the report. The original videos and their source provenance are kept as-is; this round does not pass off old videos as new recordings.

## New Acceptance After the 2026-11-20 Single-File Consolidation

The task-specific scene, expert, and success criteria were merged into `deposit_coin_motion.py`; only the Motion run entry point is kept.
The shared checker was actually rerun and passed: `check_gpu0_01`.
New report root: `<storage>/xsteer/motion_cleanup/20261120_single_file_01/outputs/`; source snapshot `code_single_file_v2`.
The recordings and action counts below are still the earlier Motion physical records; no videos were re-recorded this time. The new checker's review image and summary are in `VALIDATION.json`; the old acceptance records are fully preserved in `backup/before.tar.gz`.

Current official layout: **deposit_coin_2.json**, pinned unchanged. Pilot seed 0 maps to this file, independently of native enumeration order. Task ID remains **deposit_coin_motion**.

| Run | Native success | Actions / official budget | Transfer |
|---|---|---|---|
| `coin_layout2_native_06` — same official scene, obstacle disabled | true | 281 / 300 | right -> left verified |
| `coin_layout2_frozen_01` — exact native actions with obstacle | false | 281 / 300 | not claimed |
| `coin_layout2_obstacle_01` — replanned with obstacle | true | 285 / 300 | right -> left verified |

The full frozen action array is identical to the successful reference: SHA-256 `2e93478a71e11e796a115456bca54a81c2eb1422cd9c2fe3a0b3952c4d6a580e`.
The first **81 pickup/lift actions and coin states** also match between native and replanned execution. Reset object poses match exactly. Every recorded physics, robot, camera and scene setting matches except `/added_obstacle`.

The static obstacle remains 0.02 x 0.06 x 0.30 m, centered at x=0, y=-0.15 on the original table. Native FK and swept sphere search selected a **0.10 m front shift** of the intermediate handover, with no extra lift. Actual coin paths differ by a symmetric nearest-path maximum of 0.09964 m. This checks the transport/presentation against the added box, not a full-task zero-contact certificate.

The shared checker passes seed 0 in `coin_layout2_check_02`: repeat reset, nontrivial reset/noop, physical solve and review image. The earlier `coin_layout2_check_01` failed before launching Isaac because an incomplete entry ID was supplied; that failed call is retained.

Canonical evidence: `<storage>/xsteer/motion_review/20261120_revision_02/outputs/` and `analysis/coin_layout2_comparison_02/result.json`. Physical triplet used code revision v12; checker used v16 with the same coin runtime. No original shared asset or Git history was changed. Native reward still checks deposit and return-home; handover evidence is an extra reference-execution diagnostic, not a new policy success rule.

## Historical layout-0 results (superseded by approved layout 2)

# deposit_coin_motion Validation Record

## Migration Version

2026-11-19: migrated from an uncommitted experimental workspace on local main to the common `robodojo` baseline
`a85fd84d11bea795e784f35eae6777b3ca42cde5`. Task changes are uncommitted; not pushed.
The shared adapter, snapshot, checker, and environment versions are reused directly from the common branch.

Evidence root for this round:
`<storage>/xsteer/deposit_coin_motion/20261119_branch_migration_021858Z/`.
The full backup of the original workspace, the stash, and the old task branch are retained; historical assets are unchanged.

## Post-Migration Checks

Common checker `check_v2`: passed=true, seed 0 solved, failures=[].
Strict repeated reset, initially not successful, not successful after 10 noop steps, real-action solve, and review image all passed.
The review image was inspected manually: official coin on the left and bank on the right, central barrier and both arms retained, both arms returned home at the terminal state.

| entry | seeds | solved | failures | counterfactual |
|---|---|---|---|---|
| robodojo-motion-deposit-coin-obstacle-l02_w06_h30 | [0] | [0] | [] | Not applicable: no mutually exclusive group |

Formal reports: `outputs/check_v2/summary.json`, `review.jpg` (relative to this round's evidence root).
The first `check_v1` failed builds due to tiny object-pose differences from the native soft reset; the report is fully retained.
The task now declares `rebuild_on_reset=True`, using the rebuild mechanism already present in the common adapter; it does not change object poses,
the official settling logic, comparison precision, or success criteria.

CPU, full repository: 196 passed / 17 skipped; Ruff check / format both pass.
Skips come from other simulators, optional dependencies, and missing external data; this is not a GPU acceptance pass, nor remote CI.
New task checks include lazy import of the shared loader / solver, preservation of the official reward latch, bimanual handover,
obstacle geometry and path search, and that configuration comparisons cannot ignore changes to objects or physics parameters.
This task has no mutually exclusive counterfactual_group, so the cross-condition terminal-state exclusivity check does not apply.
No extra route success condition is added to pass the checker, and the user-confirmed task semantics are not changed.

## Post-Migration Physical Comparison

| Attempt this round | Native success | Bimanual handover verified | Actions |
|---|---|---|---|
| `base_migrated_v1`: no obstacle | true | true | 296/300 |
| `motion_migrated_v1`: default 2×6×30 cm | true | true | 298/300 |
| `frozen_migrated_v1`: obstacle-free actions replayed verbatim, with obstacle | false | Frozen actions, not replanned | 296/300 |

Motion automatically shifts forward 0.09 m and raises 0.01 m; the measured maximum distance of the coin-holding path relative to the obstacle-free path is
0.09399598 m. The first 97 actions and actual coin states are identical value by value; all original object initial states are identical value by value.
The frozen actions are exactly identical to the obstacle-free actions; the final coin did not enter the coin bank, and both arms returned home.
`qualifies_for_requested_contrast=true` in `outputs/comparison_migrated_v1/result.json`.
Native final success is determined by the reward latch and is not replaced by path metrics or per-item rubrics.

The obstacle-free action SHA-256 matches the pre-migration successful baseline:
`b4385b3b48f89faed46af0cc3efe862448ee07fe1b926e4693824a7b827fd831`.
The only recorded setting differences are the added obstacle and two identity metadata fields produced by the loader using the new task name:
`/added_obstacle`, `/native_task_name`, `/configs/eval_cfg/task_name`.
Robot, cameras, physics parameters, native object settings, and initial states are unchanged.

The three `outputs/*_migrated_v1/head.mp4` files and `outputs/comparison_migrated_v1/comparison.mp4`
are all `robot_rollout`, not state fixtures. The review image and comparison screenshots were inspected manually.
The code source for this round is `code_snapshots/migration_source_v2.tar.gz`; the final source only updated documentation,
Python file digests match, and CPU check records are in `cpu_evidence/migration/cpu/`.
Digests of the 330 original shared assets and the 9 coin-deposit incremental assets were verified unchanged.

## Historical Physical Execution Evidence

The following come from the pre-migration implementation, with provenance retained; they are not acceptance results for the common branch's new interface:

- `20261119_bimanual_correction_01`: confirmed official layout 0 with coin on the left and bank on the right, and an actual bimanual handover.
- `20261119_obstacle_adaptive_01`: automatic route selection with 18/20 cm barriers.
- `20261119_taller_obstacles_01`: 30 cm barrier, automatic 9 cm forward shift and 1 cm raise,
  success in 298/300 actions; frozen obstacle-free 296 actions failed; measured maximum path offset 9.40 cm.

All of the above directories are in `<storage>/xsteer/deposit_coin_motion/`.
Every failed attempt and the original logs are retained; the original text of the historical reports is also in the full migration backup.
This only demonstrates reference-solver feasibility on the pilot layout; no learned policy was tested and no held-out benchmark was frozen.

## Historical Migration Commit Scope (Baseline a85fd84 at the Time)

`adapter.py`, `snapshot.py`, `tools/check_task_isaac.py`, the environment version lock, and the common collaboration notes
are kept byte-for-byte identical to the common baseline. No old registry, old adapter, old platform docs, or other task tools were copied.
TASKS / SOLVERS, the task index, and the reference-plan predicates only add the coin-deposit entry.
The two original `classify_objects_semantic` SuiteEntry values are unchanged; the builder generates a dev suite of 3 entries in total.
`test_sorting_order.py` only changes "fixed 2 entries for the whole platform" to "the sorting task still has 2 entries", allowing new tasks.

## Reproduction Commands and Versions

Isaac for this round: Python 3.11.16, Isaac Sim 5.1.0.0, Torch 2.7.0+cu128, RTX PRO 5000 72GB.
RoboDojo commit `fbfbbcb3801397fa00dcffaef3ca64d97c3fe76f`; asset revision is in the task card.
The current baseline and uncommitted source are recorded separately; historical videos are not passed off as post-migration results.

```bash
source <workspace>/xsteer-deposit-coin-20261119-branch-migration-021858Z/run-env.sh
cd "$ROBODOJO_REPO"
python "$XSTEER_REPO/platforms/robodojo/tools/check_task_isaac.py" \
  --entry robodojo-motion-deposit-coin-obstacle-l02_w06_h30 \
  --output "$XSTEER_OUTPUT/<fresh-check-name>"
```

Original commands, source snapshots, CPU logs, and failed attempts are saved in `code_snapshots/`, `logs/`, and `outputs/`.
This task does not implement historical snapshot restoration (there is currently no temporal success condition or mutually exclusive goal), and makes no claims about arbitrary sizes,
other layouts, multi-seed stability, full-trajectory zero contact, or learned-policy success rates.

## d7ef776 Template Integration Record (2026-11-20)

The current baseline is `d7ef776b96a2a1e458021116096a4ff0a4cfb11d` plus the uncommitted Motion increment. Added a fixed layout copy, source manifest, standalone builder, CPU preflight, and a per-task delivery package; the scene, controller, success criteria, and entry values remain the validated version.
This consolidation did not rerun the GPU; the table below cites archived physical acceptance, and the consolidation date is not passed off as the run date.

| entry | seeds | solved | failures | reset / noop | counterfactual |
|---|---|---|---|---|---|
| `robodojo-motion-deposit-coin-obstacle-l02_w06_h30` | `[0]` | `[0]` | `[]` | Passed shared acceptance | Not applicable: no mutually exclusive group |

The full entry, raw summary, review image, and result hashes are in [VALIDATION.json](VALIDATION.json).
Consolidated evidence package: `<storage>/xsteer/motion_batch/20261120_integration_01/submissions/deposit_coin_motion/`. Run-code SHA-256 is written to the JSON; `evidence/provenance/` in the package distinguishes historical execution source from this consolidation's source.
Batch-wide CPU and structural checks are in the [integration index](../MOTION_INTEGRATION.md). Exact entry IDs for reproducing the checker are in the task card; the complete seeds are all `[0]`, not expanded to the two seeds of the semantic task.
