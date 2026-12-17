# ManiSkill3 (Panda, single-arm tabletop)

**Single arm, parallel gripper**

- **Upstream**: ManiSkill3, commit `62ff3a5` (SAPIEN 3.0.3). Installation and version pinning are in [`env/`](env/README.md).
- **Embodiment**: `panda_wristcam`; cameras are the front-view `base_camera` and the wrist `hand_camera`, both 224×224.
- **Action**: `pd_joint_pos`, 7 joint targets plus gripper open/close (±1), 8 dimensions in total.
- **Physics**: `physx_cpu`; rendering uses Vulkan.
- **Ground truth**: objects, TCP, and camera intrinsics and extrinsics are all read directly from the simulation.

## Training habits (prior)

The official ManiSkill3 demonstrations are all single-task and without language, so we generate the training set with a motion-planning expert. Every scene must be designed against the official setup of the 6 parent tasks below:

| Parent task | What training does |
|---|---|
| PickCube-v1 | Lift the red cube to the green ball in the air |
| StackCube-v1 | Stack the red cube on the green cube |
| PlaceSphere-v1 | Put the blue ball into the small bin |
| PushCube-v1 | Push the blue cube away onto the red-and-white target |
| PullCube-v1 | Pull the blue cube closer onto the red-and-white target |
| StackPyramid-v1 | Red and green cubes side by side, blue cube stacked on top of both |

In the scenes where they apply, the training objects and training goals stay in place. This way "doing what training did" is achievable, and it must be judged as failure (see `Scene.prior` and `tools/audit.py`).

## What this version does (2026-12-08, branch `instruct/ManiSkill3`)

- Scope: only the five Instruct splits; Imitate will be picked from these scenes later.
- Not evaluated yet: entries are all candidates; there is no evaluation list under `suites/maniskill3/`.
- There is only one embodiment, so a group is just two entries, A and B.

| split | Groups | Entries | Design |
|---|---:|---:|---|
| Semantic | 9 | 18 | Swap in YCB objects not seen in training (Rubik's cube, foam brick, Lego, sponge, lemon, plum, strawberry, dice, canned meat); the training object stays nearby |
| Spatial | 14 | 28 | Positions never specified in training: left/right, far/near to pick an object or goal, an unmarked region, the top of a tower |
| Rebind | 8 | 16 | Break training bindings: reversed stacking order, swapped container or goal, push and pull swapped |
| Motion | 4 | 8 | The original path fails: a barrier on the push or pull path must be bypassed around a specified left/right end; a long bar must be grasped at a specified end |
| Composition | 7 | 14 | Two training skills chained into a new task; A/B are the two orders |
| **Total** | **42** | **84** | |

Another 4 groups were not built and are recorded in `scenes.PENDING`. MS-MO-03/04/05 require carrying an object around the left or right end of a 14 cm tall barrier. The training habit lifts the object about 10 cm and carries it in a straight line, which hits the barrier. The problem is that the path the motion planner plans for the hand holding the object grazes the barrier, or does not pass through the gap, in about half of the seeds, so these are not built for now.

MS-RB-08 (put the ball on a flat marker instead of the box used in training) was also not built: a ball on a flat surface keeps rolling at about 2 cm/s with almost no deceleration and does not stop on the marker.

## Training data

- Training demonstrations are recorded by `tools/generate_demos.py` from the upstream motion-planning solutions, with the benchmark's camera pose; their g1 annotations are on Hugging Face ([COCOMatrix/XSteer](https://huggingface.co/datasets/COCOMatrix/XSteer)).
- Main camera: `front` (`base_camera`, 224×224, same pose as evaluation). TCP: the Panda `tcp` link (`ee_pose/main`).
- Object-side ground-truth tier: `gt` (simulation segmentation masks; the object center is the collision OBB center).

## Layout

```
spec.py          data structures for scenes and checks (no simulator dependency)
scenes.py        42 scene groups: objects, markers, barriers, via regions, A/B conditions, training habits
tasks/
  scene_env.py   registers scenes as subclasses of the parent tasks (XSteer-XX-NN-v1)
  monitor.py     records events after each control step and scores by condition
  solvers.py     motion-planning expert (mplib), used by check_task and the self-check
adapter.py       unified interface
predicates.py    step checks of the reference plan (event:<step key>)
variants/instruct/<split>.py
tools/           check_split.py (runs check_task per split), audit.py (check self-audit + keyframes),
                 try_scenes.py (quick sweep), debug_steps.py / debug_push.py
tests/           scene and entry checks that do not depend on the simulator
```

## Success checks

All checks live in `tasks/monitor.py`; evaluation, the solver and the self-check share the same code.

After each control step, the monitor records, for every step used by any condition in the scene, the moment it first holds. A/B of the same group share this record, so A's success snapshot can be scored directly against B.

A condition succeeds when all of the following hold:
1. Every step has held at some point; steps marked `final` still hold now.
2. In `ordered` conditions, the moments at which the steps first held follow the listed order.
3. Objects in `keep` move no more than 2 cm.
4. Barriers in `avoid` are never touched by the robot or an object.
5. A `push` object never leaves the table by more than 2 cm, i.e. it was pushed there, not carried.

| Step | Holds when | Basis |
|---|---|---|
| lift | Object center within 2.5 cm of the green ball in the air | PickCube goal_thresh |
| place / push | Object at rest, not touched by the hand, center within the horizontal threshold of the marker (push 5 cm, place 3–4 cm), bottom resting on the table | PushCube target radius |
| stack | Horizontal offset ≤ 2 cm, bottom resting on the top face of the object below (±6 mm), both blocks at rest | StackCube |
| in | Object at rest, center inside the bin, bottom resting on the bin floor | PlaceSphere |
| via | Object center enters the specified region; recorded once is enough | Motion path |
| grasp | Gripper holding the long bar, TCP in the outer quarter of the specified end | Motion grasp position |

"At rest" means linear velocity < 0.02 m/s, angular velocity < 0.5 rad/s, and no contact with the robot. Velocity is computed from the pose difference between two adjacent control steps instead of reading the velocity reported by PhysX: when a three-block tower is completely still, PhysX CPU keeps reporting a residual velocity of about 0.03 m/s.

## Acceptance

- **check_task**: each entry runs 5 seeds.
  - The solver is the motion-planning expert, which actually drives the Panda to grasp, place, push and go around, without changing simulation state. So passing check_task also shows that the robot can actually do it.
- **`tools/audit.py` self-check**: each group gets two extra checks:
  - when the expert does what training did, all conditions must be judged as failure;
  - for multi-step conditions, doing only the first step must be judged as failure.
  - It also saves per-step keyframe mosaics of the front and wrist views.
- **Expert steps**: most conditions take 200–1000 control steps; pulling the sponge in Semantic is the longest at about 2000 steps. When evaluation happens later, `max_steps` will be set from the expert step counts.

## Coordinates and wording

- The robot base is at x = −0.615; the table surface is z = 0.
- +x points away from the robot; left in the front view is −y.
- Left and right in instructions are relative to the front camera image.
