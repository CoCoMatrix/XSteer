# DexSuite (Franka + UMI gripper / Allegro dexterous hand)

**Single arm, dexterous hand**

- **Upstream**: DexSuite 0.1.1 (Genesis 0.4.3), commit `b18fdf2`; for installation and version pinning see [`env/`](env/README.md)
- **Training data**: 9 tasks officially released on Hugging Face (`dexsuite/*`, LeRobot v3, 20 Hz, front + wrist cameras 224×224)
  - pick_place, lift, push, stack: one set each for the UMI gripper and the Allegro hand
  - reach: Robotiq gripper and Allegro hand
  - pick_place_fruit, pick_place_mug, pick_place_pan, drill_to_point: Allegro hand only
  - Each set has 50 human teleoperation episodes + about 200 generated episodes (UMI additionally has 200 scripted episodes); the language is only the task name
- **Actions**: `osc_pose_abs_quat` (position offset relative to the wrist pose at reset + quaternion wxyz, 7-D) + normalized hand joint positions (UMI 2-D, Allegro 16-D), matching the dataset recordings
- **Ground truth**: read directly from simulation; objects, TCP and cameras are all available

## What this version does (2026-12-08, `instruct/DexSuite` branch)

Only the five Instruct splits are built; Imitate will later be picked from these scenes, and Iterate is not done for now.

| split | Groups | Entries (condition × embodiment) |
|---|---:|---:|
| Semantic | 17 | 60 |
| Spatial | 15 | 54 |
| Rebind | 13 | 34 |
| Motion | 9 | 30 |
| Composition | 9 | 30 |
| **Total** | **63** | **208** |

Counting rule: a group is one A/B pair of conditions in the same scene; the same condition counts once for each embodiment that has training data. The design is based on the reviewed design table design-v1 (71 groups). Differences from the design table:

- 8 groups were not built: their judgment depends on the grasped part or approach direction (DS-MO-11/12/13/14), they require holding the drill (DS-MO-07, DS-SP-19, DS-CO-12), or they require reaching under a shelf from the side (DS-MO-03; a downward-facing hand and forearm cannot get in). These need a solver that truly drives the robot, or motion planning; see `scenes.PENDING`.
- A few objects were swapped: the die and the glass cup only have bare meshes, so they were replaced with a squash ball and a tennis ball respectively (DS-SE-03, DS-SE-16).
- Every Rebind scene includes the object's training-time target (e.g. the dish rack for the mug), so "doing it the way training did" is achievable, and must be judged a failure.
- The induction cooktop follows the parent task: it has appearance but no collision, and "put it on the cooktop" is judged by the positions of the 4 burners.

## Layout

```
spec.py          data structures for scenes and judgments (no simulator dependency)
scenes.py        63 scene groups: objects, markers, barriers, via regions, A/B conditions, training habits (prior)
tasks/
  scene_env.py   registers scenes as subclasses of the parent task (dexsuite_ds_xx_nn in the DexSuite registry)
  monitor.py     records events after every control step and scores by condition
  solvers.py     solvers used by check_task
adapter.py       unified interface
predicates.py    step judgments of the reference plan (event:<step key>)
variants/instruct/<split>.py
tools/           check_split.py (run check_task per split), audit.py (judgment self-check + keyframes), debug_entry.py
tests/           scene and entry checks that do not depend on simulation
```

## Success judgment

All judgments live in `tasks/monitor.py`, shared by evaluation, the solvers and the self-check. After every control step, the monitor records, for every step used by any condition in the scene, the first time it holds. A and B of the same group share this record, so the success snapshot of A can be scored directly under B.

A condition succeeds when all of the following hold:
1. Every step has held at some point; steps marked `final` still hold now.
2. In `ordered` conditions, the first times the steps held follow the listed order.
3. Objects in `keep` are displaced by no more than 2 cm.
4. Barriers in `avoid` are never touched.
5. Objects in `push` never leave the support surface by more than 3 cm.
6. The TCP never comes within 5 cm of a `never_reach` marker (in reach scenes, the red ball used in training is such a marker).

Step types:

| Type | Holds when | Basis |
|---|---|---|
| place / push | Object is at rest, not touched by the hand, center within 3 cm horizontally of the marker, bottom resting on the marker's support surface | 3 cm threshold of parent tasks pick_place / push |
| lift | Object center within 3 cm of the mid-air marker (4 cm for new objects); recorded once is enough | parent task lift |
| in | Object is at rest, center inside the container bounding box shrunk by 3 cm (5 cm for the dish rack), below the container rim | inner box of parent tasks fruit / mug |
| on | Object is at rest, center within the shrunk top surface of the support, bottom touching the top surface | mat judgment of parent task pan |
| stack | Horizontal offset ≤ 2 cm, height difference of one block ± 1 cm, both blocks at rest | parent task stack |
| reach | TCP within 5 cm of the marker or the object's top-face center | parent task reach |
| via | Object (or TCP) center enters the specified region; recorded once is enough | Motion paths |

"At rest" = linear velocity < 0.05 m/s (the parent task's rest threshold), angular velocity < 1.5 rad/s, and no contact with the robot. The parent task only looks at linear velocity; mesh contact keeps resting fruit wobbling slightly at 0.5–0.8 rad/s, so angular velocity is only used to exclude objects that are still rolling.

The "not picked up" condition of push is evaluated per push: when the object settles again somewhere other than the target, counting restarts, so "pick it up, put it down, then push it over" counts as a push, while "carry it to the target" does not.

Placing into the frying pan is judged by the pan body: the pan's bounding box includes the handle extending toward the robot, so the judgment only uses a square region at the far end, as wide as the pan.

## Coordinates and wording

DexSuite world frame: the robot base is at the origin, x points away from the robot, z is up, and the table surface is z = 0. The front camera looks at the robot from the +x direction, so the left side of the image is -y. **"Left/right" in instructions means left/right in the front camera image**, and "near/far from the robot" means small/large x.

## Acceptance

```bash
python scripts/check_task.py --platform dexsuite                        # all entries
python platforms/dexsuite/tools/check_split.py spatial <out>            # one split
python platforms/dexsuite/tools/audit.py <out> [DS-SP-01 ...]           # judgment self-check + keyframes
pytest platforms/dexsuite/tests
```

The `check_task` solver moves objects directly to each step's target pose and then lets physics settle ([new task conventions](../../docs/specs/tasks.md) §2 allows directly modifying simulation state); reach and TCP via steps servo the arm with absolute poses. It proves that the judgments can be satisfied and that A/B are distinguishable, not that the robot can achieve them.

`tools/audit.py` checks two more things beyond `check_task`, and saves front and wrist keyframes per step:
- **prior**: perform the habitual training behavior (e.g. put the block on the red ball, put the apple and lemon into the bowl); every condition must be judged a failure;
- **partial**: in multi-step conditions, do only the first step; it must be judged a failure.


## Training data

Main camera `front` (224×224, fov 75°), object ground-truth tier `gt`. The training data are the official datasets (`dexsuite/*`, 33 repos, 3601 episodes); their g1 annotations are on Hugging Face ([COCOMatrix/XSteer](https://huggingface.co/datasets/COCOMatrix/XSteer)). The grasp-center offsets are in `calibration.json`.

## Known pitfalls

- GPU contact solving is not bitwise deterministic: resetting the same seed twice gives settled positions that differ by about 1e-8 m. On reset, the adapter first lets objects settle (clearing object velocities every 5 steps, since round fruit and balls keep wobbling), then rounds poses to 1e-5 m, zeroes velocities, and caches by (scene, hand, seed); later resets of the same seed restore the cache directly and are bitwise identical. The velocity used by the reset check is measured before zeroing.

- `BaseEnv.step` automatically resets inside the step on success, failure or reaching the horizon, and returns the observation of the next episode. The scene subclasses disable the native judgment and horizon; all scoring is done by the monitor, and episode length is controlled by the evaluation loop.
- The native observation's `state.other` contains object ground truth; the adapter only passes RGB and robot proprioception to the policy.
- `ds.make` does not forward arbitrary arguments to the task constructor, so each scene is registered as its own task name, with condition and embodiment placed in `task_kwargs` and handled by the adapter.
- In the parent tasks neither the mat nor the cooktop has collision (the mat has a separate thin collision box), so bounding boxes must use the visual meshes.
- At the home pose, the UMI gripper's TCP is offset about 10 cm along the wrist y direction; this is how the DexSuite model itself defines it.
