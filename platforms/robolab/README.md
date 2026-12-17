# RoboLab (DROID Franka, Isaac Lab)

**Single arm, parallel gripper**

- **Upstream**: NVIDIA RoboLab v0.3.3 (`dc33838`), Isaac Lab 2.2 / Isaac Sim 5.0; installation and runtime libraries are in [`env/`](env/README.md)
- **Scenes**: the 67 tabletop scenes (USD) bundled with RoboLab, 27 of which are used in this version
- **Action**: DROID joint position control, 7-dimensional joint target + 1-dimensional gripper open/close (0 open, 1 closed), consistent with RoboLab evaluation
- **Cameras**: `over_shoulder_left_camera` (main view) and `wrist_cam`, 1280×720
- **Ground truth**: read directly from the simulation, including object poses, TCP, and camera intrinsics and extrinsics

## What this version does (2026-12-09, branch `instruct/robolab`)

Only the four Instruct splits. Motion needs to judge the manner of motion, which requires a solver that actually drives the robot; it was not done in this round. Imitate and Iterate will be picked from these scenes later. This bench is not evaluated yet: entries are all candidates, and there is no evaluation list under `suites/robolab/`.

| split | Groups | Entries |
|---|---:|---:|
| Semantic | 8 | 18 |
| Spatial | 12 | 28 |
| Rebind | 18 | 36 |
| Composition | 7 | 14 |
| **Total** | **45** | **96** |

Counting rule: a group is 2–4 conditions in the same scene, one entry per condition. All 96 entries pass `check_task` (seed 0 each).

Design points:
- **Rebind**: in the scenes of official RoboLab tasks, the object is sent to a destination other than the official task's (e.g. the banana into the bowl instead of onto the plate), or the official destination is given to another object. The official tasks' destinations all remain in the scene, so "doing what training did" is achievable and will be judged as failure.
- **Spatial**: multiple identical objects that can only be distinguished by position (leftmost, nearest, farthest, front/back/left/right).
- **Semantic**: objects are referred to with words that never appear in RoboLab instructions (e.g. "eyewear", "pointing device", "crimson block").
- **Composition**: two to three existing pick-and-place skills chained in a specified order; the reversed order is the other condition.

## Layout

```
spec.py          data structures for conditions and checks (no simulator dependency)
objects.py       movable objects in each scene
scenes.py        45 scene groups and conditions
runtime.py       starts Isaac Sim (must come before import isaaclab / robolab)
tasks/
  scene_env.py   generates one RoboLab Task file per scene (keeping only the timeout termination) and builds the env
  monitor.py     records the moment each step first holds after every control step, scores by condition
  solvers.py     solver used by check_task
adapter.py       unified interface
predicates.py    step checks of the reference plan (event:<step key>)
variants/instruct/<split>.py
tools/debug_entry.py   prints an entry's checks, unsupported objects and target bounding boxes after reset and after solving
tests/           scene and entry checks that do not depend on the simulator
```

## Success checks

All checks use RoboLab's built-in predicates (`robolab.core.task.conditionals`); evaluation, the solver and the self-check share `tasks/monitor.py`:

- `in`: `object_in_container`, requires the object to touch the container and the gripper to have released
- `on`: `object_on_top`
- `left / right / front / behind`: `object_left_of` etc., in the robot's reference frame; the object must rest on the table
- `out`: `object_outside_of_and_on_surface`

A condition succeeds when all of the following hold:
1. Every step holds now;
2. The goals of the other conditions in the same group (`forbid`) do not hold now;
3. In `ordered` conditions, the moments at which the steps first held follow the listed order.

Conditions in the same group share one event record, so A's success snapshot can be scored directly against B (the distinguishable check of check_task).

The success termination of the original RoboLab tasks automatically resets the environment on success; it is removed from the generated Task files, and success is judged only by the monitor.

## Solver

`solve` modifies simulation state directly (allowed by tasks.md): in order, it teleports each step's object to a position that satisfies that step, holds the arm still for 30 steps and lets physics settle. If the step does not hold, it nudges the position or rotates by 90° and retries, up to 6 times. Goal points are restricted to the table surface; multiple objects placed into the same container are spread across different positions on the container floor. It proves that the checks can be satisfied and that conditions in the same group can be distinguished, not that the robot can necessarily do it.

## Known issues

- PhysX velocity readings for resting objects show 2–3 cm/s of contact jitter (position unchanged within 0.1 mm), so the velocity check at reset is computed from pose displacement.
- For objects inserted in a utensil rack or resting on static scene geometry, RoboLab's support detection finds no support surface; as long as the object is above the table and at rest, it is treated as supported.
- Isaac Sim occasionally hangs in its own cleanup hooks on exit, so `runtime.py` terminates the process directly on exit (preserving the original exit code).
- Removed groups: the goal state already holds in the initial scene (the spoon is already in the bowl, the orange is already on the plate), or the object does not fit in the container (granola bar into the wooden bowl, the bin holding bananas).
