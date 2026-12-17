# RoboDojo own tasks

Task code keeps the `tasks/<task_id>.py` structure required by the project; each task's description and verification records live in
`tasks/docs/<task_id>/`. This page only maintains the index and does not mix verification results of different tasks.

After the 2026-11-24 review, 27 logical tasks and 44 Instruct entries are kept: Semantic 5/10, Spatial 5/10,
Rebind 6/12, Motion 8/9, Composition 3/3 (tasks/entries). Texture-swapped tower stacking and pouring balls into the left/right vase were removed.

| Task | Parent task | split | Current scope |
|---|---|---|---|
| [classify_objects_semantic](docs/classify_objects_semantic/README.md) | classify_objects | semantic | A/B × 2 pilot seeds, check_task 4/4; state fixture, not a robot rollout |
| [fill_pen_holder_semantic](docs/fill_pen_holder_semantic/README.md) | fill_pen_holder | semantic | A/B × 2 pilot seeds, check_task 4/4; 6 types of physical negative examples pass; state fixture |
| [hang_mugs_semantic](docs/hang_mugs_semantic/README.md) | hang_mugs | semantic | Single-mug replacement, in-place initialization; A/B × 2 pilot seeds, check_task 4/4; 7 types of physical negative examples pass; state fixture |
| [organize_table_semantic](docs/organize_table_semantic/README.md) | organize_table | semantic | Functional references and opposite orders; seed 1 alarm clock moved 12 cm left; check_task 4/4, 14/14 physical negative examples; state fixture |
| [deposit_coin_semantic](docs/deposit_coin_semantic/README.md) | deposit_coin | semantic | Gold/silver coins with the same geometry, original cradle setup; check_task 4/4, 6/6 physical negative examples; real coin-drop fixture |
| [Spatial five items (left/right starting side)](docs/spatial/README.md) | fill_pen_holder, stack_bowls, put_bottles_into_dustbin, swap_T, make_toast | spatial | A/B only changes the starting side; parent task native success + starting-side check; keeps the check_task 20/20 record for A/B × 2 seeds; state fixture |
| [deposit_coin_motion](docs/deposit_coin_motion/README.md) | deposit_coin | motion | Official file deposit_coin_2; 30 cm fixed baffle, right picks / left receives 285/300; check_task 1/1, see the task verification record |

New tasks start from the [general workflow](../TASK_WORKFLOW.md), copy the [task doc template](docs/TEMPLATE.md),
and refer to the [first task's verification record](docs/classify_objects_semantic/VALIDATION.md).

`__init__.py` maintains the `TASKS` parent-task config mapping and the lazily imported `SOLVERS`; Isaac must not be imported when building the CPU suite.
The shared adapter / snapshot are not copied per task. Not every task needs to add env,
adapter or tools: only add the layouts, assets, predicates and negative examples the task actually needs; for directory responsibilities see
[CONTRIBUTING.md](../CONTRIBUTING.md).

## Motion tasks (fixed official eval layouts)

For structure, fixed layouts, separate builders, diagnostics and per-task commit packages, see the [Motion integration index](docs/MOTION_INTEGRATION.md).
Initially these used the same delivery convention as the three Semantic tasks of `d7ef776`, which keep their six A/B entries; Motion keeps nine entries per the actual design.
Currently five Semantic tasks with ten entries and eight Motion tasks with nine entries are kept.

| Task | Scene change | Current evidence |
|---|---|---|
| [hang_mugs_motion](docs/hang_mugs_motion/README.md) | Mug raised 3.5 cm, fixed pedestal | Success at step 767/800, shared acceptance passes; original actions fail after raising |
| [insert_key_motion](docs/insert_key_motion/README.md) | 1.5×6×18 cm fixed baffle | File 1 / right picks, left receives, success at step 288/300; original action replay fails, shared acceptance passes |
| [plug_in_charger_motion](docs/plug_in_charger_motion/README.md) | 1.5×8×24 cm fixed baffle | File 1 / right picks, left receives, success at step 395/400; original action replay fails, shared acceptance passes |
| [put_bottles_into_dustbin_motion](docs/put_bottles_into_dustbin_motion/README.md) | Bottles raised 4 cm, upper/lower first grasp | Upper half success at step 679/700, lower half at 681/700; bidirectional cross-condition shared acceptance passes |
| [sort_nesting_dolls_by_size_motion](docs/sort_nesting_dolls_by_size_motion/README.md) | Nesting dolls raised 1.5 cm, fixed pedestal | Centered arrangement success at step 989/1050, shared acceptance passes; initial scene unchanged |
| [stack_bowls_motion](docs/stack_bowls_motion/README.md) | Baffle restricts grasping from one side | Success at step 426/800, shared acceptance passes; original trajectory fails with the obstacle added |
| [push_T_motion](docs/push_T_motion/README.md) | Planar detour around obstacle | Success at step 515/600, shared acceptance passes; original trajectory fails with the obstacle added |

The above is single-layout physics development evidence, not policy success rates. For full paths, failure records and limitations, see each task's `VALIDATION.md`.

Below is the index of the initial batch.

The batch's overview video compiles the successful trajectories of the 8 tasks / 9 instruction conditions;
the `paired_*` videos show three-way comparisons: original scene, frozen actions with the obstacle added, and replanning. All original failed attempts and code snapshots are kept.

The current Motion implementation is unified into one `<task_motion>.py` per task, containing the scene, task-specific trajectory and `solve`. Shared tools live only in `_motion_*`; the run entry point and review UI keep only the Motion scenes, and historical comparisons remain archived. See the [cleanup notes](docs/MOTION_INTEGRATION.md).

## Rebind tasks

Objects, goals and actions all appear in training; only the binding (order / pairing) is changed to be the opposite of the training habit and equally feasible.
Each task has two mutually exclusive A/B entries, both different from the training habit; they share the goal-independent milestone history of `_rebind_order.py`.
pack_objects_into_box was checked against 100 demonstrations and has no fixed order (all 24 orders appear), so per the user's decision it is not included.

| Task | Parent task | A / B | Current evidence |
|---|---|---|---|
| [cover_blocks_rebind](docs/cover_blocks_rebind/README.md) | cover_blocks | Uncover green-blue-red / blue-red-green | check_task 4/4 (A/B × 2 seeds); state fixture |
| [play_Xylophone_rebind](docs/play_Xylophone_rebind/README.md) | play_Xylophone | Right→left / key 4 leftward then key 5 rightward | check_task 4/4; state fixture |
| [fasten_screws_rebind](docs/fasten_screws_rebind/README.md) | fasten_screws | Swap blue/white / swap white/red | Fixed blue-white-red layout; check_task 4/4; state fixture |
| [make_toast_rebind](docs/make_toast_rebind/README.md) | make_toast | Press the lever first / one slice → press → one slice | check_task 4/4 (articulation snapshot); state fixture |
| [store_laptop_and_headphones_rebind](docs/store_laptop_and_headphones_rebind/README.md) | store_laptop_and_headphones | Close → store → hang / close → hang → store | check_task 4/4 (articulation snapshot); state fixture |
| [organize_table_rebind](docs/organize_table_rebind/README.md) | organize_table | Mouse-clock-keyboard-phone / phone-keyboard-clock-mouse (parent task's original wording) | check_task 4/4; reuses the semantic check; state fixture |

The above is development acceptance on pilot seeds, not policy success rates, and does not prove robot reachability.

## Composition tasks (cross-task chains, accepted 2026-11-23)

The previous batch (prescribed order within one parent task) failed the definition review on 2026-11-23 and was deleted; the old implementation can be retrieved from `faa25e1`.
All three chains in this batch start with pour_liquid_into_cup; the second step is taken from another parent task, and the scene is assembled from the official layouts of both.
For checks, scenes, platform changes and limitations, see the [Composition task card](docs/composition/README.md).

| Task | Chain | Current evidence |
|---|---|---|
| pour_liquid_then_dustbin_composition | Pour → throw away the bottle (put_bottles_into_dustbin) | check_task 2/2 seeds; state fixture |
| pour_liquid_then_drawer_composition | Pour → place the bottle on top of the cabinet (organize_table) | check_task 2/2 seeds; state fixture |
| pour_liquid_then_fasten_screw_composition | Pour → tighten the same-color nut (fasten_screws) | check_task 2/2 seeds; state fixture |
