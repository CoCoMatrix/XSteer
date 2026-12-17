# RoboTwin Motion development handoff

The code has been consolidated into `robotwin/instruct`, covering the nine designs RT-MOT-001–009.
The commits of the original development branch `robotwin/instruct-motion` and subsequent working-tree changes have all been included.
All nine have real robot positive examples, and the standard checks on two development seeds pass for all fifteen scenes.
All remain registered as **candidate**, pending main review and a full constraint-necessity audit.

## 2026-11-23 review results

The main-side review accepted 001, 002, 003, 006 and 008. For 004 and 005, which arm to use is dictated by the instruction rather than forced by the scene;
007 and 009 demand overly precise grasp points. These four were removed from registration; their designs remain in the catalog.
Added RT-MOT-010 (place_container_plate): a 12 cm low wall stands between the bowl and the plate. The original task lifts only 10 cm
before moving sideways and hits the wall, so the object must be lifted over the top of the wall before being lowered; there are left and right scenes. check_task passes on 2 scenes × 2 seeds,
and the original-approach control (direct) fails 4/4 by hitting the wall. See [motion_wall.py](tasks/motion_wall.py) for the implementation.

## Registration and implementation

Nine logical tasks, fifteen scene entries. Trajectory and arm have three items each, each with two different geometric scenes;
the three grasp-point items have one scene each. Mirrors are not Language B, so `counterfactual_group` is left empty.
Registered seeds are `100000` and `100001`; the formal seeds `200000–200049` were not used for tuning.

- [Designs, English instructions and parent tasks](tasks/motion_catalog.py).
- [SuiteEntry registration](variants/instruct/motion.py): task, scene parameters, budget, version, oracle/checker entry points and status.
- [Solver registration](tasks/__init__.py) and [adapter](adapter.py).
- [Per-physics-step contact, grasp and path evidence](tasks/motion_evidence.py).
- [Source and asset lock](tasks/upstream.lock.json): pins upstream, the nine parent tasks and the official asset files used; added obstacles and cradles are created by code.

`guided` uses planner guidance; `direct` keeps the physical obstacles and executes the default path, wrong arm or original grasp point;
`open` removes the added obstacles but keeps the grasp-point/arm requirement. So open is not a full baseline of the original parent task,
and is not sufficient on its own to prove the necessity of the constraint. The cradle task has no removable static obstacle, so open is the same as guided.
`open-direct` removes the obstacles and executes the same default/wrong action as direct, to distinguish an action that is infeasible in itself
from a failure caused by the added geometry; it is still scored by the original variant's criteria, and the goal and constraint sub-items must be read together.
Stamp/switch also support `alternative`: it keeps obstacle-avoiding planning and tries an alternative path with the wrong arm.
All modes use the same planner fallback logic; direct only removes planning obstacles, and the physical obstacles stay enabled.

## Verification scope

The first development batch uses seeds `100000` and `100001`. The standard `check_task` over the fifteen scenes totals
**15/15 entries, 30/30 solves passed**, with no reset, initial-state or non-triviality failures.
The [summary report](tests/evidence/motion/check-motion.json) merges results from batched runs and deduplicates by entry;
it is not a fabricated single full run, and the individual raw reports and commands are kept.
The 4/4 result after adding the upright condition to the stamp supersedes the old report; for the 4/4 of the final drawer layout see
[check-drawer-v3.json](tests/evidence/motion/check-drawer-v3.json).
After the state-restore fix for the switch's fixed pose, a separate standard check was run on both scenes and two seeds; see
[check-switch-final.json](tests/evidence/motion/check-switch-final.json).

| ID | Parent task | Positive-example verification | Controls and follow-up audit |
|---|---|---|---|
| 001 | place_fan | Two channel types, two seeds each, pass | Straight path really collides; alternative-route audit pending |
| 002 | move_playingcard_away | Near/far side, two seeds each, pass | Far-side straight path really collides; alternative-route audit pending |
| 003 | put_object_cabinet | Two scenes, two seeds each, pass; real detour, interior containment and floor support | Straight path hits the baffle while holding the object; alternative-route audit on the other side pending |
| 004 | press_stapler | Two free arms, two seeds each, pass | Wrong arm breaks the load-carrying constraint; other pressing methods while holding the cradle pending |
| 005 | turn_switch | Two specified arms, two seeds each, pass | Wrong arm collides; limited IK audit of native contact poses |
| 006 | stamp_seal | Two far-side arms, two seeds each, pass, including the upright condition | Wrong arm and alternative path hit the guardrail; open control completes the original task goal |
| 007 | place_phone_stand | Two seeds pass, real stand support | Original grasp point hits the slot wall; original goal passes with the obstacle removed; other mid/lower grasps pending |
| 008 | place_shoe | Official shoe model 5, two seeds pass | Original grasp point hits the shield; original goal passes with the obstacle removed; other grasps pending |
| 009 | beat_block_hammer | Left-side target layout, two seeds pass, real handle-end grip and hammer-head contact | Original grasp point hits the guardrail; original goal and real contact pass with the obstacle removed; other proximal grasp points pending |

Standard reports: [stable tasks](tests/evidence/motion/check-stable.json),
[cards](tests/evidence/motion/check-cards.json),
[hammer](tests/evidence/motion/check-hammer-v2.json).
An earlier round sampled one item each from Semantic/Spatial/Rebind with two seeds each, and all passed; see
[check-selected.json](tests/evidence/motion/check-selected.json). The shoe's second-seed
failure in that historical report has been fixed by the current fixed asset layout and is not an open issue.

For per-run details and media digests see the [evidence index](tests/evidence/motion/index.json); for the web page selection see
the [video list](tasks/manifests/motion_review.json). Each video keeps the digest of the source it actually ran,
and the results of historical runs must not be rewritten as results of later code.

One failed default action does not mean all other methods are infeasible; batch replay of the official demonstrations and a thorough alternative-path audit are not yet done.
These tasks remain candidate, and no claim is made that the core necessity of Motion has been proven. No exploration, control or added
oracle trajectory may enter D0; the formal seeds were not used for tuning.

## Implementation details

- Contacts come from per-physics-step PhysX results with an impulse threshold of `1e-7 N·s`; contact between any robot link or the manipulated object
  and an added obstacle is rejected. A grasp requires real contact by both fingers of the same arm, and the grasp point is checked in the object's local frame.
- The settle window is 125 physics steps (0.5 s at 250 Hz), with position change below 6 mm and orientation change below 3°;
  in the switch task, the other arm's displacement is limited to 5 mm and orientation to 2°. The source snapshot is authoritative for all units and implementation.

- Stamp and drawer grasps additionally check both the pre-grasp and the final grasp pose. The upstream selector defines
  check functions for both ends but only runs the pre-grasp check; the added method reuses the original grasp points and real planning/actions, without modifying upstream.
- The drawer keeps the original joint, functional point and four 4 cm pulls; the cabinet X is randomized within ±3 mm of center, to avoid
  the parent task's wider lateral randomization putting the other arm out of reach during the drawer-pulling stage. All seeds and controls share the rule.
  The held object detours at a 60° tilt, and after entering the opening is lowered to 3 mm above the inner floor before release.
- The phone only accepts real support by the phone stand; the drawer only accepts `link_1` support, and the object's full collision envelope
  is transformed into the drawer frame to check that it lies between the actual inner walls, floor and opening height of fixed asset 46653.
- The shoe is fixed to the official `041_shoe/base5`, an asset selection allowed by the design, with the initial state on the right side so that the toe insertion direction satisfies the original goal orientation;
  all seeds and the with/without-shield controls use the same rule, with no filtering by episode outcome.
- The load cradle's reset support diagnosis accepts this pre-grasp support only when both fingers of the occupied arm have real contact and the cradle pose and height comply;
  ordinary floating objects are not covered by this exception.
- The fan/card baffles and the switch shield are rendered semi-transparent, keeping the full collision box and the original camera.
- The 45° / 135° orientations of the switch's fixed base use float32 unit quaternions, to avoid PhysX repeatedly renormalizing between two adjacent floating-point representations
  when restoring state; state comparison stays bit-exact, without loosening the comparison threshold.
- The hammer's target region is fixed to a small left-side area within the range supported by the parent task, with independent ±5 mm layout perturbation on each of the two axes;
  positive examples, wrong grasp points and open scenes share this rule, isolating the grasp-point constraint from differences between the left and right arm workspaces.

## Reproduction and videos

From the repo root, first set up the environment per the [environment notes](env/README.md). All commands below are run serially, and output directories must be new.

```bash
platforms/robotwin/env/run_instruct.sh -m platforms.robotwin.tasks.verify_motion \
  --entry RT-MOT-001 --seed 100000 --output /path/to/motion-fan-guided

platforms/robotwin/env/run_instruct.sh scripts/check_task.py \
  --platform robotwin --entry RT-MOT-001 RT-MOT-001-mirror --seeds 2 \
  --output /path/to/motion-fan-check

# Add --mode direct / open / open-direct to the same recording command, writing to another new directory.
# Stamp and switch can also use --mode alternative.
```

Recordings save the raw `head_camera`, first/last frames, a 10 fps video, per-frame criteria, object/robot/joint trajectories,
contact events, SHA-256 of all dependent source files, the initial-state physics packet digest and the state-restore result.
New runs also save `sources.zip`, containing the platform source and asset lock as actually executed; the file digests are verified item by item against the archive
contents, and the working-tree version can be reproduced by overlaying these files on the baseline commit listed in the report.
`source_commit` is interpreted together with the file digests; if the working tree had changes, the corresponding file digests are authoritative.
State restore includes the native `stage_success_tag`, and restoring an early state clears tool events that only occur later.
Recordings and the standard `solve` use the same settle wait: observe at least 500 steps, wait at most 1250 physics steps,
and keep the original 125-step settle window and position/orientation thresholds.

## Web viewer

The page requires no password and shows real run videos of the 9 candidates; it can switch between positive examples, mirrors and wrong actions,
and shows the per-item criteria, errors and reports. Obtain the corresponding run directories first, then generate from the repo root:

```bash
python -m platforms.robotwin.tasks.review_motion \
  --runs-root /path/to/motion-runs --output /path/to/motion-review
python -m platforms.robotwin.tasks.serve_review --port 8000 --directory /path/to/motion-review
```

The page is static files and can be hosted as a whole; it supports direct download of videos, trajectories and JSON, and `manifest.json` provides
per-file SHA-256. Media is not in git; git keeps the run reports and the
[overview image](../../docs/assets/tasks/robotwin_motion_review.jpg).
The hosting service must support HTTP byte-range requests (`206 Partial Content`) for video playback and seeking.
The server above implements this; the page keeps native controls, plus a play button, a loading indicator and a link to open the video directly.
The page generator uses the `imageio-ffmpeg` locked in the environment to move the MP4 index to the front and saves it as `playback.mp4`,
so public-web players can read the duration and start playback early; it only remuxes without re-encoding, and the original `oracle.mp4`
and its checksum information stay unchanged. The source, processing command and SHA-256 of the playback copy are recorded separately in the page manifest.

## Limited reachability audit

```bash
platforms/robotwin/env/run_instruct.sh -m platforms.robotwin.tasks.audit_motion_reachability \
  --entry RT-MOT-005 --seed 100000 --output /path/to/switch-ik.json
```

The tool enumerates native contact poses and samples only the joints of the arm under check, with the other joints fixed at the initial state;
it solves multiple IK solutions for each of the left and right arms, then checks each full joint solution for collision with the shield.
The stamp uses 40 poses per arm and the switch 10 poses per arm; each pose uses at most 40 initializations.
A reachable endpoint does not mean the whole motion is feasible, and a failed limited search does not mean global unreachability. It must be combined with the collision, grasp and original-task-goal criteria
from actual `direct`, `alternative` and `open-direct` runs.
This audit cannot yet replace batch replay of the official demonstrations.

In this round's [switch endpoint report](tests/evidence/motion/audit-switch-final.json), the specified left arm has 10/10
reachable endpoints that avoid the shield, while the right arm reaches 0/10 in the open scene; this shows that the switch orientation itself also affects reachability,
so the right-arm failures cannot be attributed entirely to the shield. In the [stamp endpoint report](tests/evidence/motion/audit-seal-final.json),
the near-side left arm still has 21/40 collision-free grasp endpoints; the near-side full motion actually tested and one obstacle-avoiding alternative motion
both hit the guardrail, but these results do not yet rule out other full solutions.

## Handoff order

1. First reproduce the two-seed standard checks per the evidence reports, and review the corresponding videos and source snapshots.
2. Add wrong-arm, wrong-grasp-point and alternative-path audits, and judge the role of the added geometry together with the matching open controls.
3. Extend the development seeds to `100000–100019`, and summarize solvability and constraint necessity per task.
4. Change acceptance only after main review; the formal set, the real D0 exposure audit and the baselines are frozen separately.
