# deposit_coin_motion

## Identity and Scope

| Field | Content |
|---|---|
| task / base_task | `deposit_coin_motion` / `deposit_coin` |
| track / split | `instruct` / `motion` |
| entry_id | `robodojo-motion-deposit-coin-obstacle-l02_w06_h30` |
| counterfactual_group | None; obstacle-size variants are not mutually exclusive goals, so no artificial A/B terminal-state distinction is constructed |
| Sole perturbation | Add a fixed static collision barrier; the accompanying instruction and required intermediate motions change accordingly |
| seed / layout | Official eval layout set 0 / file `deposit_coin_2.json`; pilot seed 0 is explicitly mapped to file 2 and is not held-out |
| reset | Rebuild the same official layout on every reset, keeping the original settling procedure; idempotently add one obstacle without moving the original objects |
| solve type | Privileged bimanual action solver; native IK/FK and `adapter.step`, no writes to object state |

Asset revision: `1127bda94f172d757386945af3eb3a6754d1a4e6`.
Layout SHA-256: `cead76f03f6c425eae5bb486a210a346d1d1e6f681774d78b363098393485b2e`.
`configure_evaluation()` uses the parent task's native SeedManager and verifies this file's digest; it does not modify shared assets.
Only seed 0 is currently declared; other seeds or layout sets are explicitly rejected.

## Instruction, Scene, and Success Criteria

Parent task instruction:

> Pick up the coin from the holder and insert it precisely into the coin bank.

Motion instruction:

> Pick up the coin from the holder and insert it precisely into the coin bank, while avoiding the obstacle.

The instruction constant is in `tasks/deposit_coin_motion.py`; the entry is in `variants/instruct/motion.py`.
The scene keeps one `coin0` (Rigid coin), `vertical_coin_stand`, and `piggy_bank` (Geometry).
The user-approved official file 2 has the coin on the right and the bank on the left; the reference solver picks the coin with the right hand, performs a real handover, deposits with the left hand, and finally returns both arms home. The obstacle-free parent-task control uses the same file, with only the added barrier disabled.
Robot, cameras, lighting, original objects, physics parameters, joint limits, and the 300-action budget are inherited from the parent task.

The barrier is a static USD Cube with CollisionAPI enabled. Length, width, and height along x/y/z are
0.02 / 0.06 / 0.30 m; bottom-face center (0, -0.15, table_height); the official table height is 0.765 m.
Length, width, and height are passed as explicit constructor parameters; bottom position and orientation are fixed. Invalid sizes, barriers extending beyond the tabletop, or
barriers intersecting initial task objects are rejected; the scene is not patched by moving objects or changing the seed.

`run_reward()` and `get_score()` are inherited directly from the parent task. Final success is still the native reward latch:
the coin is in the designated functional region of the coin bank and both arms have returned to their initial poses. `get_task_success()` only forwards that latch and
the native checks, without adding direction, contact-count, or zero-collision requirements; `native_deposit_coin` is used only by the reference plan.
The reference solver additionally records evidence of the actual handover, but this does not change the official evaluation success definition.

No mandatory front/left/right region is specified; the policy may choose its own route. The original success criterion has no separate zero-collision certificate,
so passing cannot be interpreted as contact-free over the full trajectory. To check whether the obstacle is effective, we additionally check that the frozen obstacle-free actions fail
and that the new path can succeed. CPU checks cover invalid sizes, initial intersection, collision intervals, and unreachable candidates.

## Implementation and Reproduction

- `tasks/deposit_coin_motion.py`: official subclass, scene parameters, task-specific trajectory, task-specific success criteria (if any), and `solve` entry point.
- `_motion_robot.py` / `_motion_geometry.py`: reused robot-control and geometry utilities; the coin-specific obstacle parameters, path search, and bimanual handover live in this task file.
- `tasks/__init__.py`: incremental TASKS / SOLVERS registration, with lazy import of Isaac tasks.
- `env/assets-deposit-coin-motion.json`: pinned sources and digests for this task's incremental assets and layout.
- `tools/solve_deposit_coin.py`: records video, raw actions, state, and settings;
  `compare_deposit_coin_paths.py` is used for path comparison; formal checks reuse the shared checker.

Reuses the [shared environment](../../../env/README.md) and [task workflow](../../../TASK_WORKFLOW.md).
In an activated Isaac environment, the output directory must be a new per-run directory under `<storage>/xsteer/`, or
use an isolated run script whose outputs are fully archived to that path as described in the validation record:

```bash
export PYTHONPATH="$XSTEER_REPO:$ROBODOJO_REPO:$ROBODOJO_REPO/XPolicyLab"
cd "$ROBODOJO_REPO"
python "$XSTEER_REPO/platforms/robodojo/tools/check_task_isaac.py" \
  --entry robodojo-motion-deposit-coin-obstacle-l02_w06_h30 \
  --output "$EVIDENCE/check_task"
python -m platforms.robodojo.tools.solve_deposit_coin \
  --output "$EVIDENCE/robot_rollout"
```

Check all declared seeds (currently only 0); do not report this as a multi-seed or policy Pilot result.
Versions, measured results, evidence, and uncovered scope are in [VALIDATION.md](VALIDATION.md).

## Delivery Entry Points Aligned with the d7ef776 Task Template

- Standalone entry point: `variants/instruct/motion.py:build_deposit_coin()`; returns only this task, while the split's `build()` aggregates all entries.
- Fixed layout: [official original copy](../../../env/layouts/deposit_coin_motion/2.json) and [sources and runtime changes](../../../env/layouts/deposit_coin_motion.sources.json). The original bytes are used, with no pre-applied stand height; the original loading and rendering logic is unchanged.
- Asset manifests: [assets-stack-bowls.json](../../../env/assets-stack-bowls.json), [assets-deposit-coin-motion.json](../../../env/assets-deposit-coin-motion.json); installation steps reuse [env](../../../env/README.md).
- Validation records: [VALIDATION.md](VALIDATION.md) retains the physical conclusions; [VALIDATION.json](VALIDATION.json) pins the complete SuiteEntry, raw report paths and digests, and run-code digests.
- CPU integration check: `tests/test_motion_delivery.py`; the original geometry, control, and counterexample checks remain in the existing test files.
- Formal delivery package: `<storage>/xsteer/motion_batch/20261120_integration_01/submissions/deposit_coin_motion/`, containing README, PR draft, MANIFEST, and a layered evidence directory.

This task has no mutually exclusive language A/B. The obstacle-free/with-obstacle comparison is scene and trajectory validation; it adds no success condition and no fabricated A/B entry.

```bash
# CPU preflight; ROBODOJO_REPO is your isolated installed asset workspace.
python -m platforms.robodojo.tools.validate_motion_task --task deposit_coin_motion \
  --output "$EVIDENCE/preflight.json" --robodojo-root "$ROBODOJO_REPO"
# On a machine with the evidence mount, add --verify-evidence to check report hashes.
python "$XSTEER_REPO/platforms/robodojo/tools/check_task_isaac.py" \
  --entry robodojo-motion-deposit-coin-obstacle-l02_w06_h30 --output "$EVIDENCE/check_task"
```

`EVIDENCE` uses a new personal directory under `<storage>/xsteer/`. CPU preflight does not launch Isaac;
the formal checker, robot videos, and original trajectory replay continue to use the tools above, serially on each GPU.
