# organize_table_semantic

The parent task is `organize_table`. It keeps the original items and orientations from upstream seeds 0 and 1, and adds semantic referring expressions, A/B orders, and the corresponding success check.
The seed 0 layout is unchanged; in seed 1 the alarm clock is moved 12 cm to the left to make room for placing the keyboard first. A and B use the same layout. Both seeds are development pilots, not a held-out set.

| Setting | Complete in order |
|---|---|
| A | device that tells time and wakes people up → decorative ornament → handheld device that controls the on-screen pointer → key-based device for typing text |
| B | key-based device for typing text → handheld device that controls the on-screen pointer → decorative ornament → device that tells time and wakes people up |

The objects correspond, in order, to alarm, garage, mouse, and keyboard. The targets are, respectively, the top of the drawer cabinet, the gray square marker,
the mouse pad, and the keyboard outline frame; orientation and upright requirements are inherited from the parent task. The full English instruction and reference plan
are generated jointly by `tasks/_table_order.py` and `variants/instruct/semantic.py`.

Each item must be released and remain still on its target for 0.12 consecutive seconds before the next item may be placed; at the end all four items must still be on valid targets,
both arms back at their home poses, and the grippers open. The history is recorded during physics steps; queries do not advance it. Reversed order or simultaneous placement cannot pass merely because the final positions
are correct. Success is not latched: removing an object after success also causes failure.

The parent task's functional-point and orientation checks are kept, and a support-surface height check is added; the bounding boxes of the alarm clock and mouse must also lie within their respective
support surfaces, preventing cases that satisfy the height but are floating or off the support surface. The bottom uses the upright
contact point from the asset metadata, not the lowest point of a tilted bounding box, which may lie below the true bottom. The cabinet top is the central surface of the fixed asset's collision
mesh (local z=0.204382824 m), not the highest point of a bounding box that includes the raised rim.
Support height tolerance is 8 mm; stillness requires position change of no more than 2 mm within a consecutive window,
and both hand TCPs at least 25 mm from the object's bounding box. The check is a geometric proxy and does not claim to check contact forces or grasp reachability.

## Files and reproduction

- `tasks/organize_table_semantic.py`: native subclass, online check, state protocol, and explicit placement fixture solver.
- `tasks/_table_order.py`: Isaac-independent instructions, stability window, and order history.
- `env/layouts/organize_table_semantic/{0,1}.json`: layouts derived from the official ones; the single displacement, provenance, and digests are in the sibling `.sources.json`.
- `env/assets-organize-table-semantic.json`: pinned versions, byte sizes, and SHA256 of 39 asset/layout files.
- `tests/test_table_order.py`: all 24 permutations, reversed targets, overlapping/transient placement, stability, and provenance checks.
- `tools/validate_organize_table_semantic.py`: positive case, sustained stability, physical negative cases, and three-camera PNGs.

Activate the Isaac environment per `env/README.md` and run from the RoboDojo root; the output directory must not already exist:

```bash
python "$XSTEER_REPO/platforms/robodojo/tools/validate_organize_table_semantic.py" \
  --seed 0 --order a --negatives --output "$ROBODOJO_EVIDENCE/physical"
python "$XSTEER_REPO/platforms/robodojo/tools/check_task_isaac.py" \
  --entry robodojo-semantic-organize-table-a robodojo-semantic-organize-table-b \
  --output "$ROBODOJO_EVIDENCE/check_task"
```

Validation results are in [VALIDATION.md](VALIDATION.md). `solve()` sets object poses directly and then runs real physics settling;
it does not inject the order or the success result. What it validates is the environment and the success check, not a robot grasp-and-place rollout.
This task does not include the annotation pipeline, and it does not claim on this basis that language-only policies must fail.
