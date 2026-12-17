# RoboTwin 2.0 (bimanual)

Uses pinned versions of RoboTwin, SAPIEN and Aloha AgileX. Instruct tasks inherit from upstream tasks,
and success checks share physical state with the expert trajectories. For installation and running, see the [environment notes](env/README.md).

The [illustrated task cards](../../docs/task_cards/robotwin.md) show, per unique Env ID, the image, a single Instruct, the success condition and the design rationale for the 25 confirmed environments, covering the 43 entries of the full suite.

| Category | Logical tasks | Eval entries | Task design |
|---|---:|---:|---|
| Semantic | 6 | 6 | [Replace the manipulated object of the parent task](tasks/semantic.py) |
| Spatial | 4 | 8 | [A/B spatial conditions in the same scene](tasks/spatial.py) |
| Rebind | 8 | 10 | [Three destination scenes and two ordering bindings](tasks/rebind.py) |
| Motion | 6 | 11 | [Trajectory, arm, grasp point](MOTION.md) |
| Composition | 4 | 8 | [Three-segment manipulation and swapped order](COMPOSITION.md) |

The code is maintained on the `robotwin/instruct` branch; after review on main, all entries are `accepted`.
In total there are 28 logical tasks and 43 suite entries.
Ordering tasks are classified under Rebind per the main review; forward-order controls do not count as new tasks.

Rebind keeps AB/CD as seen-binding controls. Training and held-out tasks follow the [custom 40/10 list](tasks/manifests/train_split.json).
Evaluation trajectories, expert trajectories and paired controls do not enter D0.

Training uses the official demonstrations of the 40 training tasks; their g1 annotations are on Hugging Face ([COCOMatrix/XSteer](https://huggingface.co/datasets/COCOMatrix/XSteer)).

The main camera is `head_camera`; object-side ground truth is `gt`.

On evaluation reset, the registered seed is tried first. If the initial state already satisfies the current condition or another condition of the same scene, the adapter discards the scene
and retries with a new seed derived deterministically from the original seed. All conditions of the same pair use the same resampling rule, and the evaluation record keeps the original seed.
If 32 consecutive attempts all yield already-successful scenes, reset raises an error. Each entry's policy action budget is declared in the suite's `task_kwargs.step_budget`;
entries in the same group share a budget, and Rebind takes the larger of its two parent tasks' budgets.

## Eval seeds and the expert check (suite v1.0)

- **How seeds were chosen**: per unit (a counterfactual group, or a single entry not in a group), seeds are tried in order starting from 100000,
  without skipping; a seed is kept when the registered reference solution succeeds on every entry in the unit, and the first 100 are taken (official: 100 episodes per task).
  Suite v1.0 uses the first 25 per entry. Both entries of a group use the same seeds.
  Each entry's seed list and the fingerprint of its entry definition are in [`eval_seeds.json`](eval_seeds.json); the rules are in [`protocol.py`](protocol.py).
  If an entry's `task`, `base_task` or `task_kwargs` changes, the frozen suite raises an error, and the seeds must be checked again first.
- **Checked again at evaluation**: the same seed does not always build the same scene on different machines (see "Known pitfalls"), so for
  every eval seed the adapter runs the reference solution on the scene before the episode, as RoboTwin's own evaluation does.
  If it fails, the adapter moves to the next scene seed derived from the eval seed (the same rule as the reset retry above) and records
  the scene seed it used; the result keeps the eval seed. The expert run roughly doubles the time per episode.
- **Seed-based paths without the check**: `dev.json` and `check_task` build scenes from the seed directly.

## Known pitfalls

- Spatial keeps the native position criteria. `place_mouse_pad` may accept a tipped-over mouse, and the front/back variants of `place_a2b_left` may also accept a tipped-over toy car. Both may pass while the object is in the air. Cup-on-coaster only checks the bottom functional point and gripper opening.
- Semantic handover only checks the final position and whether the right gripper is open. Placing into the pot only checks XY coordinates and height near the functional point. Basket tasks check native contact, distance, pose and lift; contact outside the basket may still pass.
- Rebind uses the spatial tolerances of the destination parent task. The tray and plastic box rules only check XY, and the scale's Z has only a lower bound. The plate checks position relative to the plate origin and gripper opening; the trash bin checks native volume.
- The seed-to-scene mapping changed in historical versions (upstream issue #288). Pin the upstream version when replaying, and verify the initial state against the original data episode by episode.
- Camera extrinsics use the OpenGL convention. The adapter converts them to OpenCV; TCP poses use xyz + wxyz.
- Clutter randomization excludes objects similar to the target, and the key names in `same.json` are inconsistent.
- The expert planner includes only the tabletop by default; the Motion oracle additionally includes the added obstacle boxes. Actual contact between task objects and the robot is handled by PhysX; planning success does not replace per-physics-step collision and grasp checks.
- The native expert usually picks the arm from the object's X coordinate, so arm-switch signals are rare in the original trajectories.
- Run one adapter per process; upstream tasks use a process-level working directory.
