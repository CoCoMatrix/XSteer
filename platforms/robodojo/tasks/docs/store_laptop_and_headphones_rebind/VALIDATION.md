# store_laptop_and_headphones_rebind validation record

## Version, environment, and scope

- Date: 2026-11-22 (Beijing time); machine: <gpu-host> (RTX PRO 5000 72GB); Python 3.11.16, Isaac Sim 5.1.0.0.
- XSteer: baseline `04bd48b` (origin/robodojo/instruct) + uncommitted workspace (branch `robodojo/rebind`).
  `snapshot.py` is the articulation / cloth patch shared with the Spatial branch (verbatim identical to the version on <gpu-host>); not modified separately.
- RoboDojo: `fbfbbcb3801397fa00dcffaef3ca64d97c3fe76f`; assets come from the shared asset library and were added to the local cache per task in add-only, never-overwrite mode
  (manifest `<workspace>/rebind-output/asset-sync-manifest.json`).
- Source digest before the official check: `<workspace>/rebind-output/full-f1/source-digest.txt`. Afterward, only accidentally included macOS `._*` metadata files were deleted and documentation was added; no code was changed.

## Official task check (the five official checks)

```bash
source <workspace>/rebind-env.sh
python $XSTEER_REPO/platforms/robodojo/tools/check_task_isaac.py \
  --entry robodojo-rebind-store-laptop-and-headphones-a robodojo-rebind-store-laptop-and-headphones-b --output <workspace>/rebind-output/full-f1/store-laptop-and-headphones
```

| entry | seed list | solved | failures | reset / noop | counterfactual |
|---|---|---|---|---|---|
| `robodojo-rebind-store-laptop-and-headphones-a` | [0, 1] | [0, 1] | 0 | pass | the other entry in the group judges failure on this entry's final state + history |
| `robodojo-rebind-store-laptop-and-headphones-b` | [0, 1] | [0, 1] | 0 | pass | the other entry in the group judges failure on this entry's final state + history |

- `summary.json` sha256 `0351793cb6d1ebc891ccd6212b05a1baf577bad949ec4738c829bbfea28ac9a5`; `review.jpg` sha256 `76a13fb0f706320f99e72a6b77c84c4c221a741a4bc6ba2b477f79aaa8071175`.
- Image review conclusion: both instructions are consistent with the initial / final states; the final state meets this entry's requirements.
- Development-time single-seed quick checks are in `<workspace>/rebind-output/quick-r*/` and are not official evidence.

## CPU quick checks

`ruff check .` and `ruff format --check .` pass; `pytest platforms/robodojo/tests/test_rebind_order.py`: 9 passed.
Coverage: training habit fails under A/B, A/B mutual exclusion, verdict unchanged after snapshot restore, first occurrence cannot be overwritten, missing steps fail, instruction wording and entry count.
Other failures in the full pytest run are all unrelated to this task: 6 already fail on the baseline; 8 motion delivery tests fail because the shared `snapshot.py` patch changed their digests,
and must be handled together at merge time (rerun motion evidence or update the digests).

## Limitations

- The solver is a **state fixture** (writes object poses / joint positions directly, then lets physics settle), not a robot rollout.
  It proves the criterion is satisfiable, A/B are mutually exclusive, and the scene can be built; it does not prove robot reachability, pick-and-place feasibility, or policy success.
- Seeds 0 and 1 are pilot seeds inspected during development, not held-out.
- Not done: real-robot solvability, policy pilot, OOD validity statistics, annotation production (not needed for this batch of OOD tasks).
- Evidence currently exists only locally on <gpu-host> (`<workspace>/rebind-output/full-f1`); it has not been archived to OSS and has not been pushed.
