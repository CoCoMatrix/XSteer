# RoboCasa GR1 Tabletop

GR1 uses two arms, a waist and two Fourier dexterous hands. Training data are the 24 tabletop tasks of Teleop-Sim; their g1 annotations are on Hugging Face ([COCOMatrix/XSteer](https://huggingface.co/datasets/COCOMatrix/XSteer)). The head `egoview` is the main camera; the object-side ground truth is `gt`.

**Upstream versions** are RoboCasa GR1 Tabletop `4840e67`, robosuite 1.5.1 and MuJoCo 3.2.6. Source, Python dependencies and asset checksums are in [env/](env/).

## Installation

```bash
platforms/robocasa_gr1/env/install.sh <install-dir>
source <install-dir>/bin/activate
export PYTHONPATH="$PWD" MUJOCO_GL=egl
```

On Linux you can also render on the CPU with `MUJOCO_GL=osmesa`. Teleop-Sim data versions and checksums are in [dataset.lock.json](dataset.lock.json).

## Status

| Deliverable | Status |
|---|---|
| Task list | 24 training tasks, all listed in [dataset.lock.json](dataset.lock.json). The official tasks corresponding to the six Novel entries are held out; see [Novel entries](variants/instruct/novel.py). |
| Environment and adapter | EGL rendering verified. The evaluation adapter uses the same egoview and TCP as the training annotations. |
| New tasks | Instruct entries are registered under six splits; see the table below. |

## Instruct tasks

The [illustrated task cards](../../docs/task_cards/robocasa_gr1.md) show the image, a single Instruct, the success condition and the design rationale for 36 confirmed environments, corresponding to the 60 entries of the full suite.

| Category | Tasks | Entries | Environment |
|---|---:|---:|---|
| Semantic | 6 | 12 | [Category selection within the same scene](variants/instruct/semantic.py) |
| Spatial | 6 | 12 | [Spatial selection among identical objects, containers or marked regions](variants/instruct/spatial.py) |
| Rebind | 6 | 12 | [Two destinations for the same object](variants/instruct/rebind.py) |
| Motion | 6 | 6 | [Initial pose, hand constraints or obstacle avoidance](variants/instruct/motion.py) |
| Composition | 6 | 12 | [Place in instructed order and close the door](variants/instruct/composition.py) |
| Novel | 6 | 6 | [Official tasks and shelf placement variants](variants/instruct/novel.py) |

Milk around the barrier and can over the crossbar each keep the placement and door-closing goals of their parent task. If the robot or the target object touches the added obstacle during execution, the episode fails. The full proposals are in the [task snapshot](tasks/proposals.json).

Evaluation samples by seed from the 10 render styles used in training (0–8 and 11). Regular object instances use split A. New-category objects in Semantic use aigen assets; the other objects in the scene still use split A. Shelf-level-change tasks use their respectively specified shelf assets.

GR1 custom tasks use the parent task's native success check plus the conditions required by their respective test factors. For all entries, the first policy observation is timed from step 0.

## Known pitfalls

- The native Close tasks for drawers, cabinets and microwaves only require the object center to be inside and the specified door opening to be no more than 0.005. Success can be reported even if the object partly sticks out, does not touch the bottom surface, or is still held. Rebind and Composition tasks keep this check.
- Ordinary tabletop containers keep the upstream upright threshold of 0.8. Semantic groups require the object of the named category to satisfy the native placement check while the object of the other category does not. Only the current state is checked.
- The native checks of the official PutAllObjectsInBasket and PutAllObjectsOnPlate only check that the right hand has left the object; success can be reported while the left hand is still holding it. The official tasks are not changed.
- Shelf level change uses the native container check and the nearest-level check. When the shelf model has a usable placement region, the native check can accept an object within that level that is not touching the support surface. Bimanual constraints follow the parent task; level change only checks the distance of the right hand from the object and the shelf.

## Data and assets

Teleop-Sim data and derived examples are used for non-commercial research under CC BY-NC 4.0. Goal images come from the training demonstrations. The upstream data card describes this data as teleoperation, while the GR00T N1 paper describes the corresponding tabletop training tasks as DexMimicGen augmentation; the release records do not resolve this difference. [Teleop-Sim data card](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-GR00T-Teleop-Sim)

The original Box asset links of RoboCasa v0.2 return 404. The installer instead uses the original archives from a third-party mirror and verifies SHA-256. The GR00T Sketchfab and Lightwheel archives come from NVIDIA's pinned versions. [Asset lock table](env/assets.tsv) · [Mirror archive manifest](https://huggingface.co/datasets/Tej3/robocasa-v02-kitchen-assets/blob/6710dc77871f283c94a06cf097be157c41bfe3e3/assets_manifest.json)

The book meshes referenced by some demonstrations are not included in the Sketchfab archive. The installer additionally installs `book_3` provided by the upstream maintainers and verifies SHA-256. Demonstrations missing the other meshes are recorded as skipped. [Upstream issue #17](https://github.com/robocasa/robocasa-gr1-tabletop-tasks/issues/17)

Semantic uses the aigen objects released by RoboCasa; the installer verifies the archive's SHA-256. [Pinned archive](https://huggingface.co/datasets/robocasa/robocasa-assets/blob/1b92c3d02ca4354984fec961357db0bff7b32166/aigen_objs.zip)
