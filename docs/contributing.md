# Adding a platform or tasks

A platform in XSteer is a simulator wrapped in one adapter, plus the tasks and test variants built on it. To add one you write three things: a pinned environment, an adapter, and new tasks with their entry lists. The schemas, the evaluation loop, `check_task` and a complete reference platform, RoboCasa365, are already in the repository.

```mermaid
flowchart LR
    subgraph You write
        E["env/ + adapter.py<br/>environment"]
        T["tasks/ + variants/<br/>new tasks and entry lists"]
    end
    subgraph Already in the repository
        C["scripts/check_task.py<br/>scripts/build_suite.py"]
        S["schema, _template, RoboCasa365 reference"]
    end
    E --> C
    T --> C
    C --> M{"pull request"}
```

## 1. Layout: follow RoboCasa365

```
platforms/<p>/
  README.md        upstream versions, known pitfalls, main camera and object ground-truth tier
  env/             install instructions, pinned upstream versions
  adapter.py       unified interface, written once per platform
  tasks/           new tasks: subclasses of upstream tasks plus solve(); SOLVERS in __init__.py
  variants/        entry lists: build() in <track>/<split>.py
  predicates.py    checks for each step of the reference plan
  tests/           smoke tests
```

Every file has two versions you can copy: `platforms/_template/` is a minimal example with no simulator dependency, and `platforms/robocasa365/` is a complete example running on a real simulator.

## 2. Environment and adapter

Write `env/` first: pin the upstream commit and dependency versions so the platform installs from scratch on a fresh machine. Then write `adapter.py` to wrap the simulator in the unified interface.

| Method | Purpose | What RoboCasa365 does |
|---|---|---|
| `reset(entry, seed)` | Build the environment from `entry.task` and `entry.task_kwargs` | `create_env(entry.task, seed=seed, **entry.task_kwargs)` |
| `step(action)`, `noop_action()` | Execute one action step; return an action that keeps the robot still | All-zero action |
| `privileged_state()` | Ground truth in the unified conventions: TCP pose (quaternion wxyz), cameras (OpenCV axes), object poses | Read MuJoCo sites, bodies and cameras |
| `check_success(entry)` | Call the task's built-in check | `env._check_success()` |
| `get_state()` / `set_state(state)` | Save and restore simulation state | `sim.get_state().flatten()` |
| `frame()` | RGB image of the current main-camera frame | Center camera 256×256 |

For the unified conventions on coordinates, units and cameras see [Interfaces](specs/interfaces.md) §1. Differences between platforms, such as TCP offsets and axis directions, are converted only in the adapter.

## 3. New tasks

Write a new task as a subclass of an upstream task, use the simulator's built-in check function for success directly, and add a `solve`. The entry list only states which task, which parameters and which seeds. For detailed requirements see [New task conventions](specs/tasks.md).

```python
# platforms/robocasa365/variants/instruct/spatial.py (excerpt)
SuiteEntry(
    entry_id=f"robocasa365-spatial-{side}-mug",
    base_task="PickPlaceCounterToCabinet",   # parent task
    task="TwoMugsToCabinet",                 # new task registered in tasks/two_mugs.py
    task_kwargs={"side": side},              # left or right
    counterfactual_group="robocasa365-two-mugs",
    instruction=f"put the {side} mug in the cabinet",
    seeds=[0, 1, 2, 3, 4],
    ...
)
```

Then build the dev suite and check the tasks:

```bash
python scripts/build_suite.py --platform <p>
MUJOCO_GL=egl python scripts/check_task.py --platform <p>
```

`check_task` checks five things: buildable, non-trivial, solvable, conditions distinguishable, and finally generates a review image. The figure below is the review image from the RoboCasa365 example:

![TwoMugsToCabinet review image](assets/tasks/robocasa365_two_mugs_review.jpg)

## 4. Pull request checklist

| Item | Requirement |
|---|---|
| Environment | `env/` installs with pinned versions; `pytest platforms/<p>` passes; reset, step and the success check run on one official task |
| Adapter | Observations and actions follow [Interfaces](specs/interfaces.md); attach an image showing the TCP projected onto the gripper in the main camera |
| Tasks | Every new entry passes all five `check_task` checks; the README lists known pitfalls of the success checks |
| Tests | `ruff check .`, `ruff format --check .` and `pytest -q` pass |

CI does not install simulators, so simulator-dependent tests skip there; run `check_task` and the platform's smoke tests locally and paste the summary into the pull request.
