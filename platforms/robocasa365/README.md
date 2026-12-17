# RoboCasa365 reference platform

RoboCasa365 provides single-arm manipulation and mobile manipulation with PandaOmron. Training input uses only the official pretrain/human recordings, not the target or Composite-Unseen data.

**Upstream versions**: RoboCasa commit `425684d332f135f5b30a40b321f52d15a0fe9250`, robosuite commit `5ce6643f3092639d08f7b0f90ed1c6a84f50552c` (version string 1.5.2), MuJoCo 3.3.1.

**Installation**:
1. Run `bash platforms/robocasa365/env/install.sh <install-dir>`. The installer checks out the commits above, installs the replay dependencies pinned in [raw-replay.txt](env/raw-replay.txt), and verifies and installs the five Semantic asset categories against the [asset lock](env/semantic-assets.lock.json).
2. After activating the platform environment, run `uv pip install -e '.[canvas,dev]'`.
3. Set `PYTHONPATH=$PWD`, `XSTEER_DATA` and `XSTEER_OUTPUT`. On headless Linux, also set `MUJOCO_GL=egl`.

## Adapter action format

`step()` takes the 12-dimensional vector of the PandaOmron controller. Slices use Python half-open intervals.

| Slice | Meaning |
|---|---|
| `0:3` | End-effector position delta |
| `3:6` | End-effector orientation axis-angle delta |
| `6:7` | Gripper delta, positive closes |
| `7:10` | Mobile base velocity control (translation x, translation y, yaw) |
| `10:11` | Torso position control |
| `11:12` | Control mode, positive uses base mode |

The official LeRobot recordings store these components in the order base and torso control, control mode, end-effector position, end-effector orientation, gripper. Evaluation reorders them according to the table above. The `base_task` of Composition points to the first atomic parent task in the A-version order; A/B entries of the same group use the same value.

## Status

| Deliverable | Status | Command |
|---|---|---|
| Task list | 300 training tasks ([`examples/all_tasks.json`](examples/all_tasks.json)); g1 annotations on Hugging Face ([COCOMatrix/XSteer](https://huggingface.co/datasets/COCOMatrix/XSteer)) | |
| Environment and adapter | Versions pinned; reset, step, state save/restore and success checks are implemented | `pytest platforms/robocasa365/tests/test_smoke_robocasa365.py` |
| New tasks | The six Instruct task categories are in [Semantic](variants/instruct/semantic.py), [Spatial](variants/instruct/spatial.py), [Rebind](variants/instruct/rebind.py), [Motion](variants/instruct/motion.py), [Composition](variants/instruct/composition.py), [Novel](variants/instruct/novel.py) | `python scripts/check_task.py --platform robocasa365` |

## Instruct tasks

The [illustrated task cards](../../docs/task_cards/robocasa365.md) show the image, a single Instruct, the success condition and the design rationale for 26 confirmed environments, corresponding to 47 accepted entries; the 5 Novel tasks in the table below are still candidates, and their cards will be added after acceptance.

| Category | Logical tasks | Evaluation entries | Instruction list |
|---|---:|---:|---|
| Semantic | 5 | 10 | [New categories vs. apple control](variants/instruct/semantic.py) |
| Spatial | 6 | 12 | [Instance selection and landmark regions](variants/instruct/spatial.py) |
| Rebind | 5 | 10 | [Target binding within the same scene](variants/instruct/rebind.py) |
| Motion | 5 | 5 | [Grasp and path constraints](variants/instruct/motion.py) |
| Composition | 5 | 10 | [Ordered actions and final-state constraints](variants/instruct/composition.py) |
| Novel | 5 | 5 | [Official scenes and instructions](variants/instruct/novel.py) |

The [registered subclass](tasks/novel.py) of `WashFruitColander` sorts the counter sampling regions by geometric position; fruit count, placement range and success check follow upstream.

### Why Semantic counts as a new referent

The parent task `PickPlaceCounterToCabinet` samples the target object with `obj_groups="all"`; the official sentence names the object directly,
and the scene has one additional distractor. Training therefore already requires reading the instruction to pick the object; there is no habit-only shortcut.

The five Semantic categories (lobster, artichoke, pomegranate, apricot, radish) come from RoboCasa's `aigen`
asset library. The training data uses the default sampling sources `objaverse + lightwheel`, which exclude `aigen`, so these five words never appear in the
training language; to put them in the scene, the [task class](tasks/semantic_cabinet.py) must explicitly switch `obj_registries` to
`["aigen"]`, and the assets are installed separately by [`env/install_semantic_assets.py`](env/install_semantic_assets.py).
The paired apple control uses `["objaverse"]`, the same source as training, so within a group only the named object is new.

`solve` uses simulator state to verify the success condition and that paired entries can be distinguished.

## Known pitfalls

- Pick-and-place into a cabinet keeps the upstream bounding-box and gripper-distance check. It can also pass when the object is floating or touching the inner wall.
- Drawer-to-counter keeps the upstream check for contact with any counter; touching a counter side wall can also pass.
- Sink-to-counter requires the object to touch the receiving container, the planar distance between the two to satisfy the upstream threshold, the container to touch the counter, and the gripper to be away from the object. It can also pass when the container is tilted or the object touches the container rim.
- Stove pick-and-place requires the food to touch the specified pan, a planar distance under 7 cm, and the gripper to be away from the food. The pan's initial position is set on the appliance named in the instruction, and the check keeps the upstream rule, so it can also pass after the pan has been moved away.
- The coffee machine check uses the upstream position near the dispenser; cup orientation and support contact are not part of the check.
- Semantic requires in the final state that the named category satisfies the native in-cabinet check and the other category does not. When both objects satisfy the native check, both instructions of the group fail.
- In the official CuttingToolSelection and PortionHotDogs, objects are still moving slowly after reset for some seeds. The official tasks are not changed; `check_task` only records this as a start-of-episode warning.

The main camera is `robot0_agentview_center`; the object-side ground truth is `gt`.

## License

RoboCasa code is MIT-licensed; datasets and assets are CC BY 4.0. Goal images are taken from the training demonstrations and are for training only; they must not be used as future frames during evaluation.
