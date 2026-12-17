# organize_table_semantic Validation Record

Date: 2026-11-20. Baseline is `d7ef776b96a2a1e458021116096a4ff0a4cfb11d`;
acceptance was completed in the original `robodojo` workspace. This task was committed with the semantic batch to the renamed
`robodojo/instruct` shared branch. This record does not mean a PR has been created or merged into main.

## XSteer formal acceptance

The final `check-final/summary.json` is `passed=true`, and the wrapper output is
`TASK_CHECK_VERIFIED passed=True child_exit=0`. Two seeds each for A/B, 4/4 passed, no failures.
Repeated resets with the same seed are identical value by value; reset and 10 noops are not successful; a successful history fails under the opposite instruction.
The final summary and `review.jpg` are included in the review package.

## Confirmed environment and success-check checks

- Pinned asset revision `1127bda94f172d757386945af3eb3a6754d1a4e6`; 39/39 files passed server-side digest verification.
  Large files were downloaded locally and then uploaded, without changing asset content.
- Seed 0 is byte-identical to the official layout; seed 1 only subtracts 0.12 m from the alarm clock's x coordinate. With that change reverted, the layout
  matches the official normalized digest; all other items, coordinates, and orientations are unchanged. Both are development pilots.
- CPU, full repo: 225 passed / 17 skipped; Ruff check / format check both pass.
- Independent physical checks: `physical-v2` for A/seed 0 and `physical-b1-final-v2` for B/seed 1
  are both `passed=true` (the seed 0 layout remained unchanged in later edits).
  Placement in the correct order passes, and still passes after running another 2 seconds.
- All 7 negative-case types in each group fail as expected (14/14 total): reversed order, simultaneous placement, missing alarm clock, alarm clock off the cabinet top, keyboard floating,
  wrong mouse orientation, left arm not back at home pose.
- For reversed order and simultaneous placement, the geometry/support/stability conditions of all four objects are true, both arms are at home and the grippers open;
  only the order condition is false. Object displacement and pose changes after success immediately revoke success.
- Repeated queries at every checkpoint do not change the task history; the three RGB views have a maximum pixel difference of 0 against the same native observation buffer.
  The main-camera PNGs after sustained stability for both groups, and the initial wrist views, were inspected.

## Support-surface fix and provenance

The first physics trial run found that using the highest point of the whole cabinet bbox as the tabletop wrongly rejected normal placements on the cabinet top,
because that highest point, 0.227113 m, includes the raised rim. Intersecting a central vertical ray with the fixed cabinet's collision mesh
gives the actual tabletop height of 0.204382824 m, which is now used; the 8 mm tolerance was not relaxed.

The lowest point of an ornament's tilted bounding box is also below its true bottom; the bottom height now uses each asset's metadata
`active.place.up.contact_circle.center`. After physics settling the positive case passes and the floating and off-surface negative cases fail.
The mesh-check script, asset SHA256 values, and ray intersection points are in the review package under `evidence/provenance/`.
The earlier failed `physical-v1` records are kept in the experiment directory and are not used as final passing evidence.

## Layout clearance for keyboard-first placement

In the first checker round, both A seeds and B seed 0 passed, but B seed 1 failed. A separate reproduction confirmed
that the alarm clock's initial position overlapped the keyboard target area, so placing the keyboard directly pushed it off and rotated it. To support B's keyboard-first order,
only the seed 1 alarm clock was moved 12 cm to the left, and A/B share this layout; the success conditions were not relaxed.
The original layout and the before/after digests are recorded in `.sources.json`, and CPU checks ensure there are no other layout changes.

## Evidence and boundaries

Local review package: `notes/xsteer-robodojo/submissions/organize_table_semantic/`.
Server experiment root: `<workspace>/xsteer-evidence/organize-table-semantic/`.
The SHA256 of the code that was run matches the local code; see provenance.

`solve()` sets object poses and then runs real physics settling; it does not write the history or success directly.
This validation covers the environment, the temporal success check, and the XSteer interface; it does not show robot grasp-and-place reachability or policy success rates.
Support, release, and stillness use geometric/temporal proxies and do not claim to verify contact forces. This round saved PNGs and generated no videos;
annotation was not run, and there is no claim that language-only policies must fail, nor any held-out OOD metric.
