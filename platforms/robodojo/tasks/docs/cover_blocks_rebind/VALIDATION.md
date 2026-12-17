# cover_blocks_rebind Validation Record

## Version, Environment, and Scope

- Date: 2026-11-22 (Beijing time); machine: <gpu-host> (RTX PRO 5000 72GB); Python 3.11.16, Isaac Sim 5.1.0.0.
- XSteer: baseline `04bd48b` (origin/robodojo/instruct) + uncommitted working tree (branch `robodojo/rebind`).
  `snapshot.py` is the articulation / cloth patch shared with the Spatial branch (identical byte for byte to the <gpu-host> version) and was not modified separately.
- RoboDojo: `fbfbbcb3801397fa00dcffaef3ca64d97c3fe76f`; assets come from the shared asset library and were added to the local cache per task in add-only, no-overwrite mode
  (manifest `<workspace>/rebind-output/asset-sync-manifest.json`).
- Source digest before the official check: `<workspace>/rebind-output/full-f1/source-digest.txt`. After that, only accidentally included macOS `._*` metadata files were deleted and documentation was added; code was not changed.

## Official Task Check (Five Official Checks)

```bash
source <workspace>/rebind-env.sh
python $XSTEER_REPO/platforms/robodojo/tools/check_task_isaac.py \
  --entry robodojo-rebind-cover-blocks-a robodojo-rebind-cover-blocks-b --output <workspace>/rebind-output/full-f1/cover-blocks
```

| entry | seed list | solved | failures | reset / noop | counterfactual |
|---|---|---|---|---|---|
| `robodojo-rebind-cover-blocks-a` | [0, 1] | [0, 1] | 0 | Pass | The other entry in the group fails on this entry's final state + history |
| `robodojo-rebind-cover-blocks-b` | [0, 1] | [0, 1] | 0 | Pass | The other entry in the group fails on this entry's final state + history |

- `summary.json` sha256 `75c96c9d672fbc5be86423bbbc7901b3354278387a3a1c87d21d9da9d12ab942`; `review.jpg` sha256 `ca9cf54c5193b7420ebc23ac9419f3946e6d6f47af6d55d33c4c4070214fd1f4`.
- Image review conclusion: both instructions are consistent with the initial / final states; the final states satisfy each entry's requirements.
- Development single-seed quick checks are in `<workspace>/rebind-output/quick-r*/` and are not official evidence.

## CPU Quick Checks

`ruff check .` and `ruff format --check .` pass; `pytest platforms/robodojo/tests/test_rebind_order.py`: 9 passed.
Coverage: the training habit fails under A/B, A/B are mutually exclusive, the success check is unchanged after snapshot restore, first occurrences cannot be rewritten, missing steps fail, instruction wording and entry count.
Other failures in the full pytest run are all unrelated to this task: 6 already fail on the baseline; 8 motion delivery tests fail because the shared `snapshot.py` patch changes the digest,
and need to be handled together at merge time (rerun the motion evidence or update the digest).

## Limitations

- The solver is a **state fixture** (writes object poses / joint positions directly and then lets physics settle), not a robot rollout.
  It shows that the success check can be satisfied, that A/B are mutually exclusive, and that the scene can be built; it does not show robot reachability, pick-and-place feasibility, or policy success.
- Seeds 0 and 1 are pilot seeds viewed during development, not held-out.
- Not done: real-robot solvability, policy pilot, OOD validity statistics, annotation production (not needed for this batch of OOD tasks).
- The evidence is currently only local on <gpu-host> (`<workspace>/rebind-output/full-f1`), has not been archived to OSS, and has not been pushed.
