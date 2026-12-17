# hang_mugs_semantic: Ordered-Version Acceptance

Updated: 2026-11-20. This update adds opposite A/B orders for the same scene, replacing the unordered version from November 19.
The old version's 2/2 result is not used as validation evidence for the ordering feature.
The code was committed to `robodojo` together with the three semantic tasks; no PR was created and no Release was uploaded.

## Versions

- XSteer baseline: `a85fd84d11bea795e784f35eae6777b3ca42cde5`, local `robodojo` workspace.
- The SHA256 of this task's 14 runtime/test files are included in the review package's provenance.
- RoboDojo, the Isaac config, the shared adapter / snapshot, the replaced mug, and the layouts remain at their versions from before this change.
- The pilot seeds 0 and 1 used during development are used; they are not a held-out test set.

## Check Status

CPU: 195 passed / 17 skipped; of these, this task's 17 tests pass. Repository-wide ruff and format checks pass.
Coverage includes all six orders, reverse scoring of the same history, simultaneous entry followed by sequential settling, re-hanging after an out-of-order violation, transient entry,
the handle stability window, asset identity resolution, and integrity of the original layouts.

Official GPU checker: `passed=true`; the wrapper prints `TASK_CHECK_VERIFIED passed=True child_exit=0`.

| entry | seeds | solved | failures |
|---|---|---|---|
| robodojo-semantic-hang-mugs-a | 0, 1 | 2/2 | None |
| robodojo-semantic-hang-mugs-b | 0, 1 | 2/2 | None |

Resets with the same seed are identical value by value; reset and 10 noops are both unsuccessful; the A/B success histories both fail under the opposite goal.
The official review.jpg was inspected: the A/B initial scenes are identical, and all three mugs are hanging at the end.

Independent physical validation (A, seed 1) `passed=true`: the positive case and the subsequent 3 seconds of continued stable hanging both pass;
7 negative cases (missing mug0, missing mug1, missing mug2, all off the rack, left arm not home, reverse order, simultaneous placement) all fail as expected.
In the reverse-order and simultaneous-placement cases, the current geometry and stability of all three mugs and both arms being home are all satisfied; only the order check fails.
Over the 3 continuous seconds, the mug body root position drifts by 0, 1.663, and 0.901 mm, respectively.

Video: 1920×480, 25 fps, 235 frames, 9.4 seconds; the maximum pixel difference between the three RGB streams and the same native buffer is 0.
The main camera during continued stable hanging and the middle frames of the video were inspected. The CPU log records the reasons for all skipped items.

Final server evidence:
`<workspace>/xsteer-evidence/hang-mugs-semantic-ordered/check-v3/` and
`physical-v2/`.
Local review package:
`notes/xsteer-robodojo/submissions/hang_mugs_semantic_ordered/`.
It contains the task links, a PR draft, the final checker, physical negative cases, video, CPU logs, and file digests.

## Criterion Definition and Validation Boundaries

The mug-hanging history is recorded on real physics steps; `solve()` only sets mug poses in the specified order and runs the simulation,
without writing the history or success.

The independent physical check additionally covers: missing any one mug, all off the rack, arms not home, reverse order, and simultaneous placement,
and checks stability over 3 more seconds of simulation after success. The camera RGB comparison comes from the same native observation buffer;
it only proves that the adapter does not modify the color channels and does not represent independent sensor calibration.

Early trial runs required the mug body orientation to barely rotate within 0.12 seconds, which caused normal swinging around the hook to be rejected.
This was changed to the handle functional-point stability standard used by the parent task (5 mm), with a continuous 0.12-second window added;
the parent task's hook geometry thresholds were not relaxed. Early failure reports are kept in the original experiment directory and are not mixed into the final review package.

These are environment and criterion validations; the video is a state fixture with real physical settling, not autonomous robot pick-and-place.
Handle near-hook and stability are geometric proxies; hook-threading topology and ground-truth contact forces were not verified, nor was it proven that language-only necessarily fails.
The annotation pipeline was not run, and no audit of training vocabulary coverage was performed.
