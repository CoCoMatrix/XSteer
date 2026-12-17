# Motion task delivery structure

Current baseline `fd9385a`, keeping the collaborator's 6 Semantic tasks / 11 entries and the local 8 Motion tasks / 9 entries. Task IDs, actual instructions, approved layouts, dimensions, left/right hand division of labor and success checks are all unchanged.

## One implementation file per task

```text
platforms/robodojo/tasks/
  deposit_coin_motion.py
  hang_mugs_motion.py
  insert_key_motion.py
  plug_in_charger_motion.py
  put_bottles_into_dustbin_motion.py
  sort_nesting_dolls_by_size_motion.py
  stack_bowls_motion.py
  push_T_motion.py
  _motion_scene.py       # generic pedestal/static collider creation, native reward interface
  _motion_layout.py      # reading and verifying copies of official layouts
  _motion_robot.py       # native IK, joint continuity, bimanual control and step
  _motion_control.py     # shared grasp/transport/handover control primitives
  _motion_geometry.py    # generic geometry checks
  __init__.py            # shared TASKS / SOLVERS, incremental registration
  docs/<task_motion>/    # README, VALIDATION.md, VALIDATION.json
```

Each task file contains the scene class, the task-specific reference trajectory, the task-specific history check (if any) and `solve(adapter, entry)`. There is no longer a separate `<task>_expert.py`, and the old mixed `_motion_experts.py` implementation is not kept. The shared adapter, snapshot and checker follow the platform implementation.

Task classes are defined lazily through module `__getattr__`: the native `task_registry` uses `getattr(module, task_name)` to load the native subclass; the CPU suite builder / geometry checks import only plain functions and do not start Isaac early. When modifying a task, find the corresponding class in the same file.

## Only Motion runs now

| task | Kept scene | Configs |
|---|---|---:|
| [deposit_coin_motion](deposit_coin_motion/README.md) | Official file 2, 2×6×30 cm baffle, right picks / left receives | 1 |
| [hang_mugs_motion](hang_mugs_motion/README.md) | Official file 0, mug on +3.5 cm pedestal | 1 |
| [insert_key_motion](insert_key_motion/README.md) | Official file 1, 1.5×6×18 cm baffle, right picks / left receives | 1 |
| [plug_in_charger_motion](plug_in_charger_motion/README.md) | Official file 1, 1.5×8×24 cm baffle, right picks / left receives | 1 |
| [put_bottles_into_dustbin_motion](put_bottles_into_dustbin_motion/README.md) | Official file 0, bottles on +4 cm pedestal, upper/lower first grasp | 2 |
| [sort_nesting_dolls_by_size_motion](sort_nesting_dolls_by_size_motion/README.md) | Official file 0, nesting dolls on +1.5 cm pedestal | 1 |
| [stack_bowls_motion](stack_bowls_motion/README.md) | Official file 0, 1.6×15×13 cm baffle | 1 |
| [push_T_motion](push_T_motion/README.md) | Official file 0, 4×7×6 cm baffle | 1 |

The three pedestal items keep their original design and are not additionally turned into baffle tasks. Scene dimensions must be greater than zero, and the change cannot be disabled with `obstacle_enabled=False`. The diagnostic entry point has removed `--mode base`, the old single-arm controller and frozen original-action replay; reference trajectories run only in the current Motion scenes. Native task code/assets are kept as inherited dependencies; shared assets are not copied or rewritten.

Only bottle upper/lower is a mutually exclusive language A/B, requiring the first-grasp history to match the instruction. The other tasks keep the official success conditions, and historical original-scene comparisons are not disguised as evaluation entries.

## Collaboration and verification

The per-task increment is still: a single task file, the builder in `variants/instruct/motion.py`, the necessary layouts and asset lists, CPU tests, the task description and verification records. `suites/robodojo/dev.json` is a builder artifact and still has 20 entries.

Physics recording diagnostics: `tools/run_motion_candidate.py --task <base_task>`; for coin deposit, `tools/solve_deposit_coin.py`. Formal acceptance reuses `tools/check_task_isaac.py --entry <entry_id>`. `tools/validate_motion_task.py` only does CPU checks of provenance/inputs/evidence.

Run directories must be new. Files that need seeking, such as MP4/NPZ, are first written to an isolated scratch and then archived in full to `<storage>/xsteer/`; such files are not generated directly on OSS FUSE.

This single-file cleanup and regression: `<storage>/xsteer/motion_cleanup/20261120_single_file_01/`. Old physics recordings and original-scene comparisons remain in the historical directories `<storage>/xsteer/motion_review/20261120_revision_02/`, `motion_batch/` and `deposit_coin_motion/`; the current review UI shows only Motion. Old recordings must not be labeled as newly recorded in this round.

Each task's final acceptance status and source digests are in its `VALIDATION.json`. A single-seed privileged reference success only shows the feasibility of the current configuration; it is not a policy score, multi-layout generalization or real robot success.

## env naming

Each of the eight tasks has `env/assets-<base-task>-motion.json`, corresponding to Semantic's `-semantic.json`. Layout directories and source files continue to use `<task_motion>`; `0.json` / `1.json` / `2.json` inside the directory are official layout numbers, consistent with the Semantic structure. Shared base lists keep their common names, to avoid changing other contributors' dependencies.

## Single-file version acceptance results

- New shared Isaac checker: all 8 tasks / 9 configs pass, all on the declared seed 0; the bidirectional cross-condition check for bottle upper/lower passes.
- The first parallel mug-hanging process exited with -11 without producing a report; the failure log is kept. An isolated retry with the same code and parameters passed.
- CPU: 326 passed / 17 skipped; skips do not count as simulator success. Ruff check and format all pass.
- The review page keeps only Motion scenes/trajectories, with the 9 actual instructions and the existing review comments kept; page media, exports and instruction checks pass.
- The videos are previously archived Motion physics recordings; newly generated in this round are the checker summaries and review images, and the old videos are not labeled as re-recorded in this round.
- Read-only verification of original assets passes; Git HEAD, the original staging area and stash are all unchanged, with no commit or push.
