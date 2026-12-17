# organize_table_rebind Validation Record

## Versions, environment, and scope

- Date: 2026-11-22 (Beijing time); machine: <gpu-host> (RTX PRO 5000 72GB); Python 3.11.16, Isaac Sim 5.1.0.0.
- XSteer: baseline `04bd48b` (origin/robodojo/instruct) + uncommitted working tree (branch `robodojo/rebind`).
  `snapshot.py` is the articulation / cloth patch shared with the Spatial branch (byte-identical to the version on <gpu-host>); not modified separately.
- RoboDojo: `fbfbbcb3801397fa00dcffaef3ca64d97c3fe76f`; assets come from the shared asset library and were added to the local cache per task in add-only, no-overwrite mode
  (manifest `<workspace>/rebind-output/asset-sync-manifest.json`).
- Source digest before the formal check: `<workspace>/rebind-output/full-f1/source-digest.txt`. Afterwards, only accidentally included macOS `._*` metadata files were deleted and documentation was added; no code was changed.

## Formal task check (official five items)

```bash
source <workspace>/rebind-env.sh
python $XSTEER_REPO/platforms/robodojo/tools/check_task_isaac.py \
  --entry robodojo-rebind-organize-table-a robodojo-rebind-organize-table-b --output <workspace>/rebind-output/full-f1/organize-table
```

| entry | seed list | solved | failures | reset / noop | counterfactual |
|---|---|---|---|---|---|
| `robodojo-rebind-organize-table-a` | [0, 1] | [0, 1] | 0 | Passed | The other entry in the group is judged failed on this entry's final state + history |
| `robodojo-rebind-organize-table-b` | [0, 1] | [0, 1] | 0 | Passed | The other entry in the group is judged failed on this entry's final state + history |

- `summary.json` sha256 `ecc6fe9d289b8557e55cbb23e426531c4675663be1457d92beee2fb64bf5b808`; `review.jpg` sha256 `b52914562829fbd755cf7438fbd57eb994dd0ac606fd2da7a74987af10b04c18`.
- Visual review conclusion: both instructions are consistent with the initial / final states; the final states satisfy each entry's requirements.
- Single-seed quick checks from development are in `<workspace>/rebind-output/quick-r*/` and are not formal evidence.

## CPU quick checks

`ruff check .` and `ruff format --check .` pass; `pytest platforms/robodojo/tests/test_rebind_order.py`: 9 passed.
Coverage: training habit fails under A/B, A/B are mutually exclusive, the verdict is unchanged after snapshot restore, first occurrences cannot be rewritten, missing steps fail, instruction wording and entry count.
Other failures in the full pytest run are unrelated to this task: 6 already fail at baseline; 8 motion delivery tests fail because the shared `snapshot.py` patch changes their digests,
which must be handled together at merge time (rerun the motion evidence or update the digests).

## Limitations

- The solver is a **state fixture** (writes object poses / joint positions directly, then lets physics settle), not a robot rollout.
  It shows that the check is satisfiable, that A/B are mutually exclusive, and that the scene can be built; it does not show robot reachability, grasp-and-place feasibility, or policy success.
- Seeds 0 and 1 are pilot seeds inspected during development, not held-out.
- Not done: real-robot solvability, policy pilot, OOD validity statistics, annotation production (not needed for this batch of OOD tasks).
- Evidence currently exists only locally on <gpu-host> (`<workspace>/rebind-output/full-f1`); it has not been archived to OSS and has not been pushed.
