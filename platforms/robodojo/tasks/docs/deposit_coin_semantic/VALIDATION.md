# deposit_coin_semantic Validation Record

Date: 2026-11-20. Baseline `d7ef776b96a2a1e458021116096a4ff0a4cfb11d`;
acceptance was completed in the original `robodojo` workspace and committed, together with the other semantic tasks in this batch, to
the renamed `robodojo/instruct` shared branch; this does not mean it has been merged into main.

CPU, full repository: 231 passed / 17 skipped; Ruff and format checks pass. All 10/10 pinned-revision
assets pass server-side SHA256 verification; local/server digests of the 40 run files match; see provenance.

## XSteer Formal Acceptance

To reduce wait time, A and B each ran the unmodified checker in separate Isaac processes in parallel, each testing seeds 0 and 1.
The `summary.json` of both `check-a` and `check-b` is `passed=true`, 4/4 in total, with no failures;
both wrappers report `TASK_CHECK_VERIFIED passed=True child_exit=0`.
Repeated resets with the same seed are consistent; reset and 10 noops are not successful; switching a correct state to the opposite coin-selection instruction fails.
Both raw reports and review images are retained; `check-summary.json` only aggregates the raw entries.

## Physical Validation

`physical-final/report.json`: `passed=true`, B/silver coin, seed 0.

- The original scene is not successful; the silver coin is released above the slot and passes after 3 s of physics simulation.
- It remains successful after a further 2 s of simulation; the gold coin stays on its holder.
- 6/6 counterexamples correctly fail: wrong coin deposited, both coins deposited, coin still above the slot, coin taken out, the other coin displaced from its original pose, arms not returned home.
- The wrong-coin and both-coins counterexamples confirm that the corresponding coins are actually in the bank, so a "not deposited" outcome is not passed off as a selection failure.
- Repeated queries do not change task state; at each checkpoint, the maximum pixel difference between the three RGB streams and the same native buffer is 0.
- The wrist camera was inspected: the original coin is gold, the copy is silver; size and holder are identical.

Trial runs found that snapshot restoration rebuilds the reward, so the original pose at reset must be saved as task state,
to avoid treating the in-bank position as the original pose after restoring a success snapshot. This was fixed and verified with the "coin taken out" and "other coin moved" counterexamples.
The early `physical-v1` is not used as final passing evidence.

## Evidence and Boundaries

Server: `<workspace>/xsteer-evidence/deposit-coin-semantic/`.
Local: `notes/xsteer-robodojo/submissions/deposit_coin_semantic/`.

The material change only affects the silver instance; the USDZ is not modified and no other geometry assets are introduced. After removing the added coin1
and second holder from both layouts, the normalized digests match upstream; original object positions are unchanged. The native asset description text contains
a mismatched description; color naming is based on the actual USD material and rendered images, not on that text.

Only the environment and success criteria were validated; no robot pick-and-place was executed and no annotations were generated. This round saved PNGs; no videos were generated.
