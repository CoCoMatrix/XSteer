# Conventions for New Tasks

This page explains how to add a new test task to a platform and how the core team accepts it. The complete runnable example is RoboCasa365's `TwoMugsToCabinet`.

## 1. When a new task is needed

If a test entry only changes the wording of the instruction or the visual conditions, reference the official task directly; no new task is needed. Write a new task in `platforms/<p>/tasks/` only when the scene changes (an extra copy of the same object, a different target location) or the success condition changes. One task can be reused by multiple entries: left and right are two parameters of the same task class, and Imitate also reuses Instruct's scenes.

## 2. The four parts a new task must have

Official tasks keep their native success check. A variant uses the mother task's native check and adds only the checks needed for the changed factor.

| Part | Requirement | RoboCasa example |
|---|---|---|
| Task class | A subclass of the upstream task, defined in the platform directory, registered into the upstream registry by import, without modifying upstream source | `class TwoMugsToCabinet(PickPlaceCounterToCabinet)` |
| Success check | Written in the task class's own check function; evaluation, expert scripts and data collection all share this one | `_check_success`: the target mug is in the cabinet, the gripper has moved away, and the other mug is not in the cabinet |
| `solve(adapter, entry)` | Completes the task. May use an expert script, a planner, replay of a modified demo, or directly modify the simulation state | Move the target mug's free joint into the cabinet, then run 5 idle steps |
| docstring | Three lines: mother task, what changed, what counts as success | See below |

```python
class TwoMugsToCabinet(PickPlaceCounterToCabinet):
    """Mother task: PickPlaceCounterToCabinet.
    Change: two copies of one mug on the counter, with side selecting the target.
    Success: only the named mug is in the cabinet and the gripper is away from it.
    """
```

`solve` proves two things: the success check can be satisfied, and the different conditions in one group can be told apart. It does not prove that the robot can do the task; whether the robot can do it is tested by the Pilot with real policies.

`platforms/<p>/tasks/__init__.py` imports every task file and provides `SOLVERS = {task_name: solve}`.

## 3. Entry list

`build()` in `platforms/<p>/variants/<track>/<split>.py` returns a list of `SuiteEntry`. The fields relevant to new tasks are:

| Field | Meaning | Example |
|---|---|---|
| `base_task` | The mother task, i.e., the official task name | `PickPlaceCounterToCabinet` |
| `task` | The task environment to build; can be an official task or a new task in `tasks/` | `TwoMugsToCabinet` |
| `task_kwargs` | Arguments passed to the task constructor | `{"side": "left"}` |
| `counterfactual_group` | Mutually exclusive conditions in the same scene form one group; seeds within a group must be identical | `robocasa365-two-mugs` |
| `success_predicate` | Usually left empty, meaning the task's own check is used | Left empty |
| `reference_plan` | Reference plan; each step has a check, written in `predicates.py` | First grasp the left mug, then put it into the cabinet |

## 4. Interfaces the adapter must provide

`check_task` accesses the simulator only through the adapter, so the adapter must implement the methods below. The full interface is in [Interface conventions](interfaces.md) §2.

| Method | Purpose |
|---|---|
| `reset(entry, seed)` | Builds the environment from `entry.task` and `entry.task_kwargs` |
| `step(action)`, `noop_action()` | Executes one action step; `noop_action()` returns an action that keeps the robot still |
| `check_success(entry)` | Calls the task's own check |
| `get_state()` / `set_state(state)` | Saves and restores simulation state; the state format is up to the platform |
| `reset_objects()` / `reset_issues()` | Provide the support and velocity of each movable object after settling. The platform may report additional scene issues |
| `is_official_task(entry)` | The platform may use this to confirm that the entry uses an upstream task class directly |
| `frame()` | Returns the current RGB frame of the main camera |
| `privileged_state()` | Ground truth in the unified conventions, including object poses |

## 5. Acceptance: `check_task`

```bash
MUJOCO_GL=egl python scripts/check_task.py --platform <p>
```

By default it checks every entry with a registered solver and all registered seeds of each entry. For debugging, use `--entry` to select entries and `--seeds N` to check only the first N seeds.

| Check | How | Pass criterion |
|---|---|---|
| Buildable | Reset twice with the same seed | The two full simulation snapshots match, including robot, joints, target objects and clutter |
| Non-trivial | Check at reset and after each `noop_action()`. By default runs 10 steps, and at least covers the platform's success window | False throughout |
| Valid initial scene | After idle steps, check object support, velocity and platform diagnostics | Objects are supported by a surface, container or object on them within the workspace. Linear velocity ≤ 0.02 m/s, angular velocity ≤ 0.2 rad/s, and the platform reports no issues |
| Solvable | Run `solve`, then check | At least 80% of seeds check true |
| Distinguishable | Save a snapshot after A succeeds. Rebuild B with the same seed, confirm the initial snapshot differs from A's success snapshot, then restore and read back | The full simulation state read back equals A's snapshot, and B checks false. The platform may exclude from the comparison success counters recomputed from B's target |
| Review image | One row per entry: instruction, initial frame, final frame | The core team confirms by looking at the image |

Results are written to `$XSTEER_OUTPUT/check_task/<p>/summary.json` and `review.jpg`. For upstream official tasks that the platform uses directly without subclassing, initial-scene validity issues are written to the entry's `warnings` and printed to stderr. The check continues to run the solver. For custom tasks (including local subclasses of upstream tasks), initial-scene issues still count as failures. All other check criteria are the same for all tasks. Any failure makes the command exit non-zero and prints the entry, seed and check item.

The RoboCasa365 example takes about 3 minutes in one run on real simulation on this machine; all 5 seeds of both entries pass. The generated review image is below:

![TwoMugsToCabinet review image](../assets/tasks/robocasa365_two_mugs_review.jpg)

## 6. Follow-up recommendations for Motion tasks

When designing a Motion variant, verify that the mother task's default motion tends to fail in the new scene, and confirm that the robot can complete the task when guided. Pick N official demos of the mother task and replay them in the modified scene. Count demos that collide or fail the mother task's native success condition as failures, and report the number and rate of failures. Then verify with a robot-reachable guidance trajectory that the task can be completed.

No platform has completed this verification yet. Treat it as a design recommendation for future work.
