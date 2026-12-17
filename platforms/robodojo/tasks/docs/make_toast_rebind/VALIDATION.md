# make_toast_rebind validation record

## Version, environment, and scope

- Date: 2026-11-22 (Beijing time); machine: <gpu-host> (RTX PRO 5000 72GB); Python 3.11.16, Isaac Sim 5.1.0.0.
- XSteer: baseline `04bd48b` (origin/robodojo/instruct) + uncommitted working tree (branch `robodojo/rebind`).
  `snapshot.py` is the articulation / cloth patch shared with the Spatial branch (identical verbatim to the version on <gpu-host>); not modified separately.
- RoboDojo: `fbfbbcb3801397fa00dcffaef3ca64d97c3fe76f`; assets come from the shared asset library and were added to the local cache per task in add-only, no-overwrite mode
  (manifest `<workspace>/rebind-output/asset-sync-manifest.json`).
- Source digest before the formal check: `<workspace>/rebind-output/full-f1/source-digest.txt`. Afterwards, only accidentally included macOS `._*` metadata files were deleted and documentation was added; no code was changed.

## Formal task check (official five items)

```bash
source <workspace>/rebind-env.sh
python $XSTEER_REPO/platforms/robodojo/tools/check_task_isaac.py \
  --entry robodojo-rebind-make-toast-a robodojo-rebind-make-toast-b --output <workspace>/rebind-output/full-f1/make-toast
```

| entry | seed list | solved | failures | reset / noop | counterfactual |
|---|---|---|---|---|---|
| `robodojo-rebind-make-toast-a` | [0, 1] | [0, 1] | 0 | Passed | The other entry in the group is judged failed on this entry's final state + history |
| `robodojo-rebind-make-toast-b` | [0, 1] | [0, 1] | 0 | Passed | The other entry in the group is judged failed on this entry's final state + history |

- `summary.json` sha256 `68aa2af3f8b2d09e2f94bb0a1a07a5e847b44ccf737c7d173696e25860dd374c`; `review.jpg` sha256 `054a76e95b38ab1fe64087bc27f7e2d746cba74f3d1133a9092323948d9ae316`.
- Visual inspection conclusion: both instructions are consistent with the initial / final states; the final states satisfy each entry's requirements.
- Single-seed quick checks from development are in `<workspace>/rebind-output/quick-r*/` and are not formal evidence.

## CPU quick checks

`ruff check .` and `ruff format --check .` pass; `pytest platforms/robodojo/tests/test_rebind_order.py`: 9 passed.
Coverage: training habit fails under A/B, A/B mutual exclusion, judgment unchanged after snapshot restore, first occurrence cannot be rewritten, missing steps fail, instruction wording and entry count.
Other failures in the full pytest run are unrelated to this task: 6 already fail on the baseline; 8 motion delivery tests fail because the shared `snapshot.py` patch changes the digest,
and must be handled together at merge time (rerun motion evidence or update the digest).

## Limitations

- The solver is a **state fixture** (writes object poses / joint positions directly and then lets physics settle), not a robot rollout.
  It shows that the judgment is satisfiable, A/B are mutually exclusive, and the scene can be built; it does not show robot reachability, pick-and-place feasibility, or policy success.
- Seeds 0, 1 are pilot seeds inspected during development, not held-out.
- Not done: real-robot solvability, policy pilot, OOD validity statistics, annotation production (not needed for this batch of OOD tasks).
- Evidence is currently only local on <gpu-host> (`<workspace>/rebind-output/full-f1`); it has not been archived to OSS or pushed.
