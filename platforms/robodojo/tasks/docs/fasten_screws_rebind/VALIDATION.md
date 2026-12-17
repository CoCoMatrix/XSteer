# fasten_screws_rebind Validation Record

## Version, Environment, and Scope

- Date: 2026-11-22 (Beijing time); machine: <gpu-host> (RTX PRO 5000 72GB); Python 3.11.16, Isaac Sim 5.1.0.0.
- XSteer: baseline `04bd48b` (origin/robodojo/instruct) + uncommitted workspace (branch `robodojo/rebind`).
  `snapshot.py` is the articulated-body / cloth patch shared by the Spatial branch (byte-for-byte identical to the version on <gpu-host>), not modified separately.
- RoboDojo: `fbfbbcb3801397fa00dcffaef3ca64d97c3fe76f`; assets come from the shared asset library, added per task to the local cache in add-only, no-overwrite mode
  (manifest `<workspace>/rebind-output/asset-sync-manifest.json`).
- Source digest before the formal check: `<workspace>/rebind-output/full-f1/source-digest.txt`. Afterwards, only mistakenly included macOS `._*` metadata files were removed and documentation was added; no code was changed.

## Formal Task Check (Five Official Items)

```bash
source <workspace>/rebind-env.sh
python $XSTEER_REPO/platforms/robodojo/tools/check_task_isaac.py \
  --entry robodojo-rebind-fasten-screws-a robodojo-rebind-fasten-screws-b --output <workspace>/rebind-output/full-f1/fasten-screws
```

| entry | seed list | solved | failures | reset / noop | counterfactual |
|---|---|---|---|---|---|
| `robodojo-rebind-fasten-screws-a` | [0, 1] | [0, 1] | 0 | Passed | The other entry in the group is judged a failure on this entry's terminal state + history |
| `robodojo-rebind-fasten-screws-b` | [0, 1] | [0, 1] | 0 | Passed | The other entry in the group is judged a failure on this entry's terminal state + history |

- `summary.json` sha256 `7a60d5e22cf9172d933aa9004fe728ef6f4d73893007ae54219ea48af03e3132`; `review.jpg` sha256 `49618f1259729ddaa8a49b93f71701d7ba72a875b5c9f0f6601f72e75c8d12b4`.
- Image inspection conclusion: both instructions are consistent with the initial / terminal states; the terminal states satisfy each entry's requirements.
- Development single-seed quick checks are in `<workspace>/rebind-output/quick-r*/` and are not used as formal evidence.

## CPU Quick Checks

`ruff check .` and `ruff format --check .` pass; `pytest platforms/robodojo/tests/test_rebind_order.py`: 9 passed.
Coverage: the training habit fails under A/B, A/B mutual exclusivity, success check unchanged after snapshot restoration, first occurrence cannot be rewritten, missing-step failure, instruction wording, and entry count.
Other failures in the full pytest run are all unrelated to this task: 6 already fail on the baseline; 8 motion delivery tests fail because the shared `snapshot.py` patch changed digests,
which must be handled uniformly at merge time (rerun motion evidence or update digests).

## Limitations

- The solver is a **state fixture** (directly writes object poses / joint positions and then lets physics settle), not a robot rollout.
  It shows that the success criteria are satisfiable, A/B are mutually exclusive, and the scene can be built; it does not show robot reachability, pick-and-place feasibility, or policy success.
- Seeds 0 and 1 are pilot seeds viewed during development, not held-out.
- Not done: real-robot solvability, policy Pilot, OOD validity statistics, annotation production (not needed for this batch of OOD tasks).
- Evidence is currently only local on <gpu-host> (`<workspace>/rebind-output/full-f1`); it has not yet been archived to OSS, nor pushed.
