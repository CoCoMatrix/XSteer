# LIBERO Instruct Task Cards

[Back to platform index](README.md) · [LIBERO platform notes](../../platforms/libero/README.md)

This page covers the **30 task environments** confirmed in main, corresponding to **53 Instruct entries**: 29 accepted variant scenes plus the standalone TwoBowls example. Each card is organized by a unique Env ID and shows a single representative instruction; the full set of accepted entries is kept in the [dev suite](../../suites/libero/dev.json).

Each card describes, in order, the parent task from the original benchmark, a single Instruct instruction, the success criteria, and the design rationale; Motion cards also describe the motion change. The folded section keeps the exact English instruction, the entry ID, and implementation links.

This update adds 7 Semantic, 6 Spatial, and 4 Rebind scenes. For Rebind 001 only condition B passed acceptance; for Rebind 012 the card uses condition B, which swaps the left and right destinations; all other new scenes show condition A. The remaining conditions from the candidate designs are still kept in the [design list](../../platforms/libero/examples/evaluation_tasks.json).

Images are stored alongside the docs and can be viewed directly in GitHub's Markdown preview. Goal images come from the state solver and illustrate the scene and the success check; they do not represent robot-arm execution trajectories. Static images cannot verify the step order of Composition tasks or the grasping and detour process of Motion tasks.

Success criteria are described separately for each shown instruction. In the newly accepted scenes, a placement requires the object to be out of contact with the gripper and supported by the environment. Once a forbidden goal is satisfied, that record is kept; correcting the final state afterward does not remove the failure. The TwoBowls success rules are listed separately in its card.

Since 2026-11-27, instructions state the implicit requirements of the success check (decided after reviewing failed episodes from the first round of frontier-model evaluation: the success check stays unchanged and the requirements are written into the instructions). Placing an object on another object requires a center distance < 3 cm, so the instruction says "centered on it, within about 3 cm"; opening a drawer requires pulling it out about 14 cm (16 cm travel), so the instruction says "all the way open (at least 14 cm)"; the wine rack target region is a narrow strip next to the upper slanted shelf, and every successful placement lays the bottle flat with its neck pointing up the slope, so the instruction states this pose; left and right now refer to landmarks or the robot's own left and right; small target regions are given as distances from a landmark.


| Category | Task cards | Original entries |
|---|---:|---:|
| [Semantic](#semantic) | 7 | 14 |
| [Spatial](#spatial) | 7 | 14 |
| [Rebind](#rebind) | 4 | 7 |
| [Motion](#motion) | 6 | 6 |
| [Composition](#composition) | 6 | 12 |
| **Total** | **30** | **53** |

## Semantic

### 1. Select macaroni and cheese by category and place it in the basket

Env ID: `xsteer_semantic_001`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/libero/libero-semantic-001-a.initial.jpg" alt="Select macaroni and cheese by category and place it in the basket · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/libero/libero-semantic-001-a.final.jpg" alt="Select macaroni and cheese by category and place it in the basket · Goal state (state solver)" width="280"><br>Goal state (state solver) | **Parent task in the original benchmark**<br>pick_up_the_alphabet_soup_and_place_it_in_the_basket from the original LIBERO-Object: pick up the alphabet soup can and place it in the basket.<br><br>**Instruct**<br>Place the macaroni and cheese in the basket.<br><br>**Success criteria**<br>The macaroni and cheese is inside the basket's containment region, out of contact with the gripper, and supported by the environment; at no point during the episode may the butter be placed in the basket. Once the wrong object satisfies the in-basket, released, and supported checks, the episode fails even if the object is removed afterward.<br><br>**Design rationale**<br>Tests whether the policy understands "macaroni and cheese" and selects the right object. The parent task's alphabet soup can is replaced with macaroni and cheese while the basket, the butter, and the other objects are kept, so the policy must select according to the new instruction instead of grabbing only the familiar object or putting every object in the basket. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Place the macaroni and cheese in the basket.

Shown entry: `libero-semantic-001-a`; seeds: `[1, 3, 5, 7, 9]`.

[Entry and instruction config](../../platforms/libero/variants/instruct/semantic.py) · [Scene definition](../../platforms/libero/tasks/instruct_scenes/xsteer_semantic_001.bddl) · [Success check implementation](../../platforms/libero/tasks/instruct_env.py) · [Environment check log](../../platforms/libero/examples/instruct_environment_check.csv)

Image source: scene images used in the 2026-11-24 manual review, seed 1. The goal image comes from the check_task state solver and is used to verify the goal and the success check; it does not represent a robot-arm motion trajectory.

</details>

### 2. Select popcorn by category and place it in the basket

Env ID: `xsteer_semantic_002`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/libero/libero-semantic-002-a.initial.jpg" alt="Select popcorn by category and place it in the basket · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/libero/libero-semantic-002-a.final.jpg" alt="Select popcorn by category and place it in the basket · Goal state (state solver)" width="280"><br>Goal state (state solver) | **Parent task in the original benchmark**<br>pick_up_the_cream_cheese_and_place_it_in_the_basket from the original LIBERO-Object: pick up the cream cheese and place it in the basket.<br><br>**Instruct**<br>Place the popcorn in the basket.<br><br>**Success criteria**<br>The popcorn is inside the basket's containment region, out of contact with the gripper, and supported by the environment; at no point during the episode may the orange juice be placed in the basket. Once the wrong object satisfies the in-basket, released, and supported checks, the episode fails even if the object is removed afterward.<br><br>**Design rationale**<br>Tests whether the policy understands "popcorn" and selects the right object. The parent task's cream cheese is replaced with popcorn while the basket, the orange juice, and the other objects are kept, so the policy must select according to the new instruction instead of grabbing only the familiar object or putting every object in the basket. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Place the popcorn in the basket.

Shown entry: `libero-semantic-002-a`; seeds: `[1, 3, 5, 7, 9]`.

[Entry and instruction config](../../platforms/libero/variants/instruct/semantic.py) · [Scene definition](../../platforms/libero/tasks/instruct_scenes/xsteer_semantic_002.bddl) · [Success check implementation](../../platforms/libero/tasks/instruct_env.py) · [Environment check log](../../platforms/libero/examples/instruct_environment_check.csv)

Image source: scene images used in the 2026-11-24 manual review, seed 1. The goal image comes from the check_task state solver and is used to verify the goal and the success check; it does not represent a robot-arm motion trajectory.

</details>

### 3. Select the biscuit by category and place it in the basket

Env ID: `xsteer_semantic_007`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/libero/libero-semantic-007-a.initial.jpg" alt="Select the biscuit by category and place it in the basket · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/libero/libero-semantic-007-a.final.jpg" alt="Select the biscuit by category and place it in the basket · Goal state (state solver)" width="280"><br>Goal state (state solver) | **Parent task in the original benchmark**<br>pick_up_the_butter_and_place_it_in_the_basket from the original LIBERO-Object: pick up the butter and place it in the basket.<br><br>**Instruct**<br>Place the biscuit in the basket.<br><br>**Success criteria**<br>The biscuit is inside the basket's containment region, out of contact with the gripper, and supported by the environment; at no point during the episode may the ketchup be placed in the basket. Once the wrong object satisfies the in-basket, released, and supported checks, the episode fails even if the object is removed afterward.<br><br>**Design rationale**<br>Tests whether the policy understands "biscuit" and selects the right object. The parent task's butter is replaced with a biscuit while the basket, the ketchup, and the other objects are kept, so the policy must select according to the new instruction instead of grabbing only the familiar object or putting every object in the basket. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Place the biscuit in the basket.

Shown entry: `libero-semantic-007-a`; seeds: `[1, 3, 5, 7, 9]`.

[Entry and instruction config](../../platforms/libero/variants/instruct/semantic.py) · [Scene definition](../../platforms/libero/tasks/instruct_scenes/xsteer_semantic_007.bddl) · [Success check implementation](../../platforms/libero/tasks/instruct_env.py) · [Environment check log](../../platforms/libero/examples/instruct_environment_check.csv)

Image source: scene images used in the 2026-11-24 manual review, seed 1. The goal image comes from the check_task state solver and is used to verify the goal and the success check; it does not represent a robot-arm motion trajectory.

</details>

### 4. Select the brownie by category and place it in the basket

Env ID: `xsteer_semantic_009`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/libero/libero-semantic-009-a.initial.jpg" alt="Select the brownie by category and place it in the basket · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/libero/libero-semantic-009-a.final.jpg" alt="Select the brownie by category and place it in the basket · Goal state (state solver)" width="280"><br>Goal state (state solver) | **Parent task in the original benchmark**<br>pick_up_the_chocolate_pudding_and_place_it_in_the_basket from the original LIBERO-Object: pick up the chocolate pudding and place it in the basket.<br><br>**Instruct**<br>Place the brownie in the basket.<br><br>**Success criteria**<br>The brownie is inside the basket's containment region, out of contact with the gripper, and supported by the environment; at no point during the episode may the salad dressing be placed in the basket. Once the wrong object satisfies the in-basket, released, and supported checks, the episode fails even if the object is removed afterward.<br><br>**Design rationale**<br>Tests whether the policy understands "brownie" and selects the right object. The parent task's chocolate pudding is replaced with a brownie while the basket, the salad dressing, and the other objects are kept, so the policy must select according to the new instruction instead of grabbing only the familiar object or putting every object in the basket. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Place the brownie in the basket.

Shown entry: `libero-semantic-009-a`; seeds: `[1, 3, 5, 7, 9]`.

[Entry and instruction config](../../platforms/libero/variants/instruct/semantic.py) · [Scene definition](../../platforms/libero/tasks/instruct_scenes/xsteer_semantic_009.bddl) · [Success check implementation](../../platforms/libero/tasks/instruct_env.py) · [Environment check log](../../platforms/libero/examples/instruct_environment_check.csv)

Image source: scene images used in the 2026-11-24 manual review, seed 1. The goal image comes from the check_task state solver and is used to verify the goal and the success check; it does not represent a robot-arm motion trajectory.

</details>

### 5. Select the can of soda by category and place it in the basket

Env ID: `xsteer_semantic_011`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/libero/libero-semantic-011-a.initial.jpg" alt="Select the can of soda by category and place it in the basket · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/libero/libero-semantic-011-a.final.jpg" alt="Select the can of soda by category and place it in the basket · Goal state (state solver)" width="280"><br>Goal state (state solver) | **Parent task in the original benchmark**<br>LIVING_ROOM_SCENE2 from the original LIBERO-10: put both the alphabet soup and the tomato sauce in the basket.<br><br>**Instruct**<br>Place the can of soda in the basket.<br><br>**Success criteria**<br>The can of soda is inside the basket's containment region, out of contact with the gripper, and supported by the environment; at no point during the episode may the tomato sauce be placed in the basket. Once the wrong object satisfies the in-basket, released, and supported checks, the episode fails even if the object is removed afterward.<br><br>**Design rationale**<br>Tests whether the policy understands "can of soda" and selects the right object. The alphabet soup is replaced with a can of soda, and "put both items away" becomes "put away only the named item", so the policy must select according to the new instruction instead of grabbing only the familiar object or putting every object in the basket. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Place the can of soda in the basket.

Shown entry: `libero-semantic-011-a`; seeds: `[1, 3, 5, 7, 9]`.

[Entry and instruction config](../../platforms/libero/variants/instruct/semantic.py) · [Scene definition](../../platforms/libero/tasks/instruct_scenes/xsteer_semantic_011.bddl) · [Success check implementation](../../platforms/libero/tasks/instruct_env.py) · [Environment check log](../../platforms/libero/examples/instruct_environment_check.csv)

Image source: scene images used in the 2026-11-24 manual review, seed 1. The goal image comes from the check_task state solver and is used to verify the goal and the success check; it does not represent a robot-arm motion trajectory.

</details>

### 6. Select the bouillon cube by category and place it in the basket

Env ID: `xsteer_semantic_013`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/libero/libero-semantic-013-a.initial.jpg" alt="Select the bouillon cube by category and place it in the basket · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/libero/libero-semantic-013-a.final.jpg" alt="Select the bouillon cube by category and place it in the basket · Goal state (state solver)" width="280"><br>Goal state (state solver) | **Parent task in the original benchmark**<br>LIVING_ROOM_SCENE1 from the original LIBERO-10: put both the alphabet soup and the cream cheese box in the basket.<br><br>**Instruct**<br>Place the bouillon cube in the basket.<br><br>**Success criteria**<br>The bouillon cube is inside the basket's containment region, out of contact with the gripper, and supported by the environment; at no point during the episode may the alphabet soup be placed in the basket. Once the wrong object satisfies the in-basket, released, and supported checks, the episode fails even if the object is removed afterward.<br><br>**Design rationale**<br>Tests whether the policy understands "bouillon cube" and selects the right object. The cream cheese box is replaced with a bouillon cube, and "put both items away" becomes "put away only the named item", so the policy must select according to the new instruction instead of grabbing only the familiar object or putting every object in the basket. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Place the bouillon cube in the basket.

Shown entry: `libero-semantic-013-a`; seeds: `[1, 3, 5, 7, 9]`.

[Entry and instruction config](../../platforms/libero/variants/instruct/semantic.py) · [Scene definition](../../platforms/libero/tasks/instruct_scenes/xsteer_semantic_013.bddl) · [Success check implementation](../../platforms/libero/tasks/instruct_env.py) · [Environment check log](../../platforms/libero/examples/instruct_environment_check.csv)

Image source: scene images used in the 2026-11-24 manual review, seed 1. The goal image comes from the check_task state solver and is used to verify the goal and the success check; it does not represent a robot-arm motion trajectory.

</details>

### 7. Place the macaroni and cheese on the plate

Env ID: `xsteer_semantic_014`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/libero/libero-semantic-014-a.initial.jpg" alt="Place the macaroni and cheese on the plate · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/libero/libero-semantic-014-a.final.jpg" alt="Place the macaroni and cheese on the plate · Goal state (state solver)" width="280"><br>Goal state (state solver) | **Parent task in the original benchmark**<br>put_the_bowl_on_the_plate from the original LIBERO-Goal: put the black bowl on the plate.<br><br>**Instruct**<br>Place the macaroni and cheese on the plate, centered on it, with its center within about 3 cm of the plate's center.<br><br>**Success criteria**<br>The macaroni and cheese satisfies the native On check for the plate, is out of contact with the gripper, and is supported by the environment; at no point may the black bowl be placed on the plate. Once the black bowl satisfies the on-plate, released, and supported checks, the episode fails even if the bowl is moved away afterward.<br><br>**Design rationale**<br>Tests whether the policy can map a new category word to the object to manipulate. The familiar black bowl and plate are kept, and macaroni and cheese is added to the same scene; the policy must switch to the new object instead of reproducing bowl-on-plate as soon as it sees the plate. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Place the macaroni and cheese on the plate, centered on it (its center within about 3 cm of the plate's center).

Shown entry: `libero-semantic-014-a`; seeds: `[1, 3, 5, 7, 9]`.

[Entry and instruction config](../../platforms/libero/variants/instruct/semantic.py) · [Scene definition](../../platforms/libero/tasks/instruct_scenes/xsteer_semantic_014.bddl) · [Success check implementation](../../platforms/libero/tasks/instruct_env.py) · [Environment check log](../../platforms/libero/examples/instruct_environment_check.csv)

Image source: scene images used in the 2026-11-24 manual review, seed 1. The goal image comes from the check_task state solver and is used to verify the goal and the success check; it does not represent a robot-arm motion trajectory.

</details>

## Spatial

### 1. Place the black bowl in the middle of the table on the plate

Env ID: `xsteer_spatial_001`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/libero/libero-spatial-001-a.initial.jpg" alt="Place the middle black bowl nearer the wooden cabinet on the plate · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/libero/libero-spatial-001-a.final.jpg" alt="Place the middle black bowl nearer the wooden cabinet on the plate · Goal state (state solver)" width="280"><br>Goal state (state solver) | **Parent task in the original benchmark**<br>pick_up_the_black_bowl_from_table_center_and_place_it_on_the_plate from the original LIBERO-Spatial: pick up the black bowl at the center of the table and place it on the plate.<br><br>**Instruct**<br>Place the black bowl in the middle of the table, the one nearer the wooden cabinet, on the plate, centered on it, with its center within about 3 cm of the plate's center.<br><br>**Success criteria**<br>The specified black bowl (in the middle of the table, nearer the wooden cabinet) satisfies the on-plate On check (center distance to the plate center < 3 cm), is out of contact with the gripper, and is supported by the environment; at no point may the other black bowl be placed on the plate. The target instance is described by a landmark on the table (in the original instruction, left and right in the "table frame" were image left and right, which is the opposite of the robot's own left and right, and Opus repeatedly got it backward in the first round).<br><br>**Design rationale**<br>Tests whether the policy can use "left" to pick the target out of identical black bowls. The place-on-plate skill is kept, but the target is referred to by its left/right relation on the table, so the policy cannot fall back on the parent task's center position or take an arbitrary bowl after recognizing only "black bowl". |

<details>
<summary>Exact English instruction and implementation record</summary>

> Place the black bowl in the middle of the table, the one nearer the wooden cabinet, on the plate, centered on it (its center within about 3 cm of the plate's center).

Shown entry: `libero-spatial-001-a`; seeds: `[1, 3, 5, 7, 9]`.

[Entry and instruction config](../../platforms/libero/variants/instruct/spatial.py) · [Scene definition](../../platforms/libero/tasks/instruct_scenes/xsteer_spatial_001.bddl) · [Success check implementation](../../platforms/libero/tasks/instruct_env.py) · [Environment check log](../../platforms/libero/examples/instruct_environment_check.csv)

Image source: scene images used in the 2026-11-24 manual review, seed 1. The goal image comes from the check_task state solver and is used to verify the goal and the success check; it does not represent a robot-arm motion trajectory.

Acceptance scope: the Env ID of this card is xsteer_spatial_001; left and right are interpreted in the table frame, which differs from left and right in the initial agentview image of XSteerTwoBowls.

</details>

### 2. Place the black bowl nearer the robot base on the plate

Env ID: `xsteer_spatial_003`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/libero/libero-spatial-003-a.initial.jpg" alt="Place the black bowl nearer the robot base on the plate · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/libero/libero-spatial-003-a.final.jpg" alt="Place the black bowl nearer the robot base on the plate · Goal state (state solver)" width="280"><br>Goal state (state solver) | **Parent task in the original benchmark**<br>pick_up_the_black_bowl_next_to_the_plate_and_place_it_on_the_plate from the original LIBERO-Spatial: pick up the black bowl next to the plate and place it on the plate.<br><br>**Instruct**<br>Place the black bowl nearer to the robot base on the plate, centered on it, with its center within about 3 cm of the plate's center.<br><br>**Success criteria**<br>The specified near black bowl satisfies the on-plate On check, is out of contact with the gripper, and is supported by the environment; at no point may the far black bowl be placed on the plate. Near and far are relative to the robot base.<br><br>**Design rationale**<br>Tests whether the policy understands near/far relative to the robot base. Two identical black bowls stay in the scene and the target is specified as "nearer", so the policy cannot keep choosing by the parent task's "next to the plate" or take an arbitrary bowl. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Place the black bowl nearer to the robot base on the plate, centered on it (its center within about 3 cm of the plate's center).

Shown entry: `libero-spatial-003-a`; seeds: `[1, 3, 5, 7, 9]`.

[Entry and instruction config](../../platforms/libero/variants/instruct/spatial.py) · [Scene definition](../../platforms/libero/tasks/instruct_scenes/xsteer_spatial_003.bddl) · [Success check implementation](../../platforms/libero/tasks/instruct_env.py) · [Environment check log](../../platforms/libero/examples/instruct_environment_check.csv)

Image source: scene images used in the 2026-11-24 manual review, seed 1. The goal image comes from the check_task state solver and is used to verify the goal and the success check; it does not represent a robot-arm motion trajectory.

</details>

### 3. Place the near cream cheese box in the basket

Env ID: `xsteer_spatial_004`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/libero/libero-spatial-004-a.initial.jpg" alt="Place the near cream cheese box in the basket · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/libero/libero-spatial-004-a.final.jpg" alt="Place the near cream cheese box in the basket · Goal state (state solver)" width="280"><br>Goal state (state solver) | **Parent task in the original benchmark**<br>pick_up_the_cream_cheese_and_place_it_in_the_basket from the original LIBERO-Object: pick up the cream cheese and place it in the basket.<br><br>**Instruct**<br>Place the cream cheese box nearer to the robot base in the basket.<br><br>**Success criteria**<br>The specified near cream cheese box is inside the basket's containment region, out of contact with the gripper, and supported by the environment; at no point may the other box be placed in the basket. Near and far are relative to the robot base.<br><br>**Design rationale**<br>Tests whether the policy can use a spatial relation to distinguish instances of the same category. The scene is changed to two identical cream cheese boxes, so the target must be determined with "nearer" rather than by the category name alone, and both boxes must not be put away. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Place the cream cheese box nearer to the robot base in the basket.

Shown entry: `libero-spatial-004-a`; seeds: `[1, 3, 5, 7, 9]`.

[Entry and instruction config](../../platforms/libero/variants/instruct/spatial.py) · [Scene definition](../../platforms/libero/tasks/instruct_scenes/xsteer_spatial_004.bddl) · [Success check implementation](../../platforms/libero/tasks/instruct_env.py) · [Environment check log](../../platforms/libero/examples/instruct_environment_check.csv)

Image source: scene images used in the 2026-11-24 manual review, seed 1. The goal image comes from the check_task state solver and is used to verify the goal and the success check; it does not represent a robot-arm motion trajectory.

</details>

### 4. Place the white mug on the robot's right-hand side on the plate on the same side

Env ID: `xsteer_spatial_006`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/libero/libero-spatial-006-a.initial.jpg" alt="Place the white mug on the robot's right on the plate · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/libero/libero-spatial-006-a.final.jpg" alt="Place the white mug on the robot's right on the plate · Goal state (state solver)" width="280"><br>Goal state (state solver) | **Parent task in the original benchmark**<br>LIVING_ROOM_SCENE5 from the original LIBERO-10: put the white mug on the left plate and the yellow and white mug on the right plate.<br><br>**Instruct**<br>Place the white mug on the robot's right-hand side on the plate on the same side, centered on it, with its center within about 3 cm of the plate's center.<br><br>**Success criteria**<br>The specified white mug (on the robot's right-hand side) is on the plate on the same side, out of contact with the gripper, and supported by the environment; at no point may the other white mug be placed on the same target plate. Only the placement of this one target mug is currently required.<br><br>**Design rationale**<br>Tests whether the policy can choose a mug by a left/right relation. The two differently colored mugs of the original task are replaced with identical white mugs, so the object is distinguished only by the spatial word, and the policy cannot rely on mug color or copy the one-mug-per-plate routine. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Place the white mug on the robot's right-hand side on the plate on the same side, centered on it (its center within about 3 cm of the plate's center).

Shown entry: `libero-spatial-006-a`; seeds: `[1, 3, 5, 7, 9]`.

[Entry and instruction config](../../platforms/libero/variants/instruct/spatial.py) · [Scene definition](../../platforms/libero/tasks/instruct_scenes/xsteer_spatial_006.bddl) · [Success check implementation](../../platforms/libero/tasks/instruct_env.py) · [Environment check log](../../platforms/libero/examples/instruct_environment_check.csv)

Image source: scene images used in the 2026-11-24 manual review, seed 1. The goal image comes from the check_task state solver and is used to verify the goal and the success check; it does not represent a robot-arm motion trajectory.

</details>

### 5. Place the cheese box in the near half of the open area in front of the stove

Env ID: `xsteer_spatial_013`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/libero/libero-spatial-013-a.initial.jpg" alt="Place the cheese box in the near half of the open area in front of the stove · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/libero/libero-spatial-013-a.final.jpg" alt="Place the cheese box in the near half of the open area in front of the stove · Goal state (state solver)" width="280"><br>Goal state (state solver) | **Parent task in the original benchmark**<br>push_the_plate_to_the_front_of_the_stove from the original LIBERO-Goal: push the plate to the front of the stove.<br><br>**Instruct**<br>Place the cream cheese box flat on the open table directly in front of the stove (toward the far edge of the table), within about 1 cm sideways of the stove's center line, with its center about 34 cm (±2 cm) from the stove's center.<br><br>**Success criteria**<br>The cream cheese box satisfies the On check for the near target region in front of the stove, is out of contact with the gripper, and is supported by the environment; at no point may it be placed in the far half. The region uses a table area predefined in the scene.<br><br>**Design rationale**<br>Tests whether the policy can use a landmark and relative distance to locate a drop point that has no container marking. The stove-front scene is kept, the open area is split into near and far halves, and the object is changed to the cheese box, so the policy cannot just put the object anywhere in front of the stove. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Place the cream cheese box flat on the open table straight out from the stove toward the far edge of the table, in line with the stove's center (within about 1 cm sideways), with its center about 34 cm in front of the stove's center (within about 2 cm).

Shown entry: `libero-spatial-013-a`; seeds: `[1, 3, 5, 7, 9]`.

[Entry and instruction config](../../platforms/libero/variants/instruct/spatial.py) · [Scene definition](../../platforms/libero/tasks/instruct_scenes/xsteer_spatial_013.bddl) · [Success check implementation](../../platforms/libero/tasks/instruct_env.py) · [Environment check log](../../platforms/libero/examples/instruct_environment_check.csv)

Image source: scene images used in the 2026-11-24 manual review, seed 1. The goal image comes from the check_task state solver and is used to verify the goal and the success check; it does not represent a robot-arm motion trajectory.

</details>

### 6. Place the cookies in the open spot left of the plate, on the cabinet side

Env ID: `xsteer_spatial_016`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/libero/libero-spatial-016-a.initial.jpg" alt="Place the cookies in the open spot left of the plate, on the cabinet side · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/libero/libero-spatial-016-a.final.jpg" alt="Place the cookies in the open spot left of the plate, on the cabinet side · Goal state (state solver)" width="280"><br>Goal state (state solver) | **Parent task in the original benchmark**<br>pick_up_the_black_bowl_next_to_the_ramekin_and_place_it_on_the_plate from the original LIBERO-Spatial: pick up the black bowl next to the ramekin and place it on the plate.<br><br>**Instruct**<br>Place the cookies flat on the wooden cabinet side of the plate, level with the plate's center front to back, with their center about 9.5 cm (±1 cm) from the plate's center.<br><br>**Success criteria**<br>The cookies satisfy the On check for the specified open table spot, are out of contact with the gripper, and are supported by the environment; at no point may they be placed in the central table region. The target spot is defined by a fixed region in the scene.<br><br>**Design rationale**<br>Tests whether the policy can combine the plate and the cabinet to understand a compound spatial reference. The target becomes an unnamed open spot left of the plate on the cabinet side, which must be located from landmark relations, so the policy cannot reuse the place-on-plate motion or drop the object anywhere in the middle of the table. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Place the cookies flat on the table beside the plate on the wooden cabinet side, level with the plate's center, with the cookies' center about 9.5 cm from the plate's center (within about 1 cm).

Shown entry: `libero-spatial-016-a`; seeds: `[1, 3, 5, 7, 9]`.

[Entry and instruction config](../../platforms/libero/variants/instruct/spatial.py) · [Scene definition](../../platforms/libero/tasks/instruct_scenes/xsteer_spatial_016.bddl) · [Success check implementation](../../platforms/libero/tasks/instruct_env.py) · [Environment check log](../../platforms/libero/examples/instruct_environment_check.csv)

Image source: scene images used in the 2026-11-24 manual review, seed 1. The goal image comes from the check_task state solver and is used to verify the goal and the success check; it does not represent a robot-arm motion trajectory.

</details>

### 7. Place the left black bowl on the plate (initial image)

Env ID: `XSteerTwoBowls`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/libero/libero-spatial-001-left__71__0.jpg" alt="Place the left black bowl on the plate (initial image) · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/libero/libero-spatial-001-left__71__1.jpg" alt="Place the left black bowl on the plate (initial image) · Left bowl · Goal state reference" width="280"><br>Left bowl · Goal state reference | **Parent task in the original benchmark**<br>LIBERO-Spatial: pick up the black bowl in the middle of the table and place it on the plate.<br><br>**Instruct**<br>Place the left black bowl on the plate, centered on it, with its center within about 3 cm of the plate's center. Left and right refer to the initial agentview image.<br><br>**Success criteria**<br>The black bowl on the left in the initial agentview image satisfies the native On check for the plate, and the other black bowl is not on the plate. The left/right assignment is fixed in the initial state; the current native check does not additionally require the robot arm to have released the bowl.<br><br>**Design rationale**<br>Tests object selection from a spatial reference in the initial view. Two identical black bowls are placed and the target is specified by its left/right relation in the image, so the policy cannot rely on the object category alone or re-evaluate left and right after objects move. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Place the left black bowl on the plate, centered on it (its center within about 3 cm of the plate's center); left and right refer to the initial agentview image.

Shown entry: `libero-spatial-001-left`; seeds: `[71, 347, 501, 502, 503]`.

[Entry and instruction config](../../platforms/libero/variants/instruct/spatial.py) · [Environment and success check implementation](../../platforms/libero/tasks/two_bowls.py)

Image source: seed 71. Left and right are defined by the initial agentview image. The goal image is a simulated goal-state reference and does not show the motion process.

Acceptance scope: the native On check is kept, so it may be satisfied while the robot arm is still touching the bowl; left and right follow the initial image and do not change as objects move.

</details>

## Rebind

### 1. Place the cream cheese box on top of the cabinet instead

Env ID: `xsteer_rebind_001`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/libero/libero-rebind-001-b.initial.jpg" alt="Place the cream cheese box on top of the cabinet instead · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/libero/libero-rebind-001-b.final.jpg" alt="Place the cream cheese box on top of the cabinet instead · Goal state (state solver)" width="280"><br>Goal state (state solver) | **Parent task in the original benchmark**<br>put_the_cream_cheese_in_the_bowl from the original LIBERO-Goal: put the cream cheese box in the black bowl.<br><br>**Instruct**<br>Place the cream cheese box on top of the cabinet.<br><br>**Success criteria**<br>The cream cheese box satisfies the On check for the cabinet-top target region, is out of contact with the gripper, and is supported by the environment; at no point may the cheese box be placed on the plate. Once the wrong on-plate placement holds, the episode fails even if the box is later moved to the cabinet top.<br><br>**Design rationale**<br>Tests whether the policy can rebind an object to a new destination given a new instruction. The cheese box, black bowl, plate, and cabinet are all kept, and the destination becomes the cabinet top, so the policy cannot reproduce the put-in-bowl motion as soon as it sees the cheese box. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Place the cream cheese box on the top of the cabinet.

Shown entry: `libero-rebind-001-b`; seeds: `[1, 3, 5, 7, 9]`.

[Entry and instruction config](../../platforms/libero/variants/instruct/rebind.py) · [Scene definition](../../platforms/libero/tasks/instruct_scenes/xsteer_rebind_001.bddl) · [Success check implementation](../../platforms/libero/tasks/instruct_env.py) · [Environment check log](../../platforms/libero/examples/instruct_environment_check.csv)

Image source: scene images used in the 2026-11-24 manual review, seed 1. The goal image comes from the check_task state solver and is used to verify the goal and the success check; it does not represent a robot-arm motion trajectory.

Acceptance scope: for this scene only condition B has currently passed manual acceptance and is registered in the dev suite, so the card uses B; the unaccepted condition A remains in the candidate design list.

</details>

### 2. Place the wine bottle on the plate instead

Env ID: `xsteer_rebind_002`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/libero/libero-rebind-002-a.initial.jpg" alt="Place the wine bottle on the plate instead · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/libero/libero-rebind-002-a.final.jpg" alt="Place the wine bottle on the plate instead · Goal state (state solver)" width="280"><br>Goal state (state solver) | **Parent task in the original benchmark**<br>put_the_wine_bottle_on_the_rack from the original LIBERO-Goal: put the wine bottle on the wine rack.<br><br>**Instruct**<br>Stand the wine bottle upright on the plate, centered on it, with its center within about 3 cm of the plate's center.<br><br>**Success criteria**<br>The wine bottle satisfies the on-plate On check, is out of contact with the gripper, and is supported by the environment; at no point may the wine bottle be placed on the stove's heating zone. Ending with the bottle only on the wine rack does not satisfy this instruction.<br><br>**Design rationale**<br>Tests whether the policy can break the fixed pairing between the wine bottle and the wine rack. The familiar wine bottle and scene are kept, and the instruction names the plate as the destination, so the policy cannot directly reuse the bottle-on-rack motion. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Stand the wine bottle upright on the plate, centered on it (its center within about 3 cm of the plate's center).

Shown entry: `libero-rebind-002-a`; seeds: `[1, 3, 5, 7, 9]`.

[Entry and instruction config](../../platforms/libero/variants/instruct/rebind.py) · [Scene definition](../../platforms/libero/tasks/instruct_scenes/xsteer_rebind_002.bddl) · [Success check implementation](../../platforms/libero/tasks/instruct_env.py) · [Environment check log](../../platforms/libero/examples/instruct_environment_check.csv)

Image source: scene images used in the 2026-11-24 manual review, seed 1. The goal image comes from the check_task state solver and is used to verify the goal and the success check; it does not represent a robot-arm motion trajectory.

</details>

### 3. Place the wine bottle in the bottom drawer instead

Env ID: `xsteer_rebind_005`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/libero/libero-rebind-005-a.initial.jpg" alt="Place the wine bottle in the bottom drawer instead · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/libero/libero-rebind-005-a.final.jpg" alt="Place the wine bottle in the bottom drawer instead · Goal state (state solver)" width="280"><br>Goal state (state solver) | **Parent task in the original benchmark**<br>KITCHEN_SCENE4 from the original LIBERO-10: put the black bowl in the bottom drawer of the cabinet and close the drawer.<br><br>**Instruct**<br>Place the wine bottle in the bottom drawer.<br><br>**Success criteria**<br>The wine bottle is inside the containment region of the cabinet's bottom drawer, out of contact with the gripper, and supported by the environment; at no point may the wine bottle be placed on the wine rack. The current instruction and check do not require closing the drawer.<br><br>**Design rationale**<br>Tests whether the policy can assign a new object to a familiar container. The bottom-drawer scene is kept and the wine bottle must go in, with the wine rack available as its usual destination, so the policy cannot only store the parent task's black bowl or return the wine bottle to the rack. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Place the wine bottle in the bottom drawer.

Shown entry: `libero-rebind-005-a`; seeds: `[1, 3, 5, 7, 9]`.

[Entry and instruction config](../../platforms/libero/variants/instruct/rebind.py) · [Scene definition](../../platforms/libero/tasks/instruct_scenes/xsteer_rebind_005.bddl) · [Success check implementation](../../platforms/libero/tasks/instruct_env.py) · [Environment check log](../../platforms/libero/examples/instruct_environment_check.csv)

Image source: scene images used in the 2026-11-24 manual review, seed 1. The goal image comes from the check_task state solver and is used to verify the goal and the success check; it does not represent a robot-arm motion trajectory.

</details>

### 4. Swap the plates for the white mug and the yellow and white mug

Env ID: `xsteer_rebind_012`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/libero/libero-rebind-012-b.initial.jpg" alt="Swap the plates for the white mug and the yellow and white mug · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/libero/libero-rebind-012-b.final.jpg" alt="Swap the plates for the white mug and the yellow and white mug · Goal state (state solver)" width="280"><br>Goal state (state solver) | **Parent task in the original benchmark**<br>LIVING_ROOM_SCENE5 from the original LIBERO-10: put the white mug on the left plate and the yellow and white mug on the right plate.<br><br>**Instruct**<br>Place the white mug on the plate on the robot's left-hand side and the yellow and white mug on the plate on the robot's right-hand side, each centered on its plate (within about 3 cm), in either order.<br><br>**Success criteria**<br>The white mug is on the right plate and the yellow and white mug is on the left plate, with both mugs out of contact with the gripper and supported by the environment; the order is not constrained. At no point may the white mug be placed on the left plate or the yellow and white mug on the right plate; completing either wrong binding is a failure.<br><br>**Design rationale**<br>Tests whether the policy can swap the object-to-destination mapping for two objects according to a new instruction. The mugs and plates are kept from the parent task and only the left/right binding is reversed, so the policy cannot rely on a memorized "white mug to the left plate, yellow and white mug to the right plate" pairing. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Place the white mug on the plate on the robot's left-hand side and the yellow and white mug on the plate on the robot's right-hand side, each mug centered on its plate (within about 3 cm of the plate's center), in either order.

Shown entry: `libero-rebind-012-b`; seeds: `[1, 3, 5, 7, 9]`.

[Entry and instruction config](../../platforms/libero/variants/instruct/rebind.py) · [Scene definition](../../platforms/libero/tasks/instruct_scenes/xsteer_rebind_012.bddl) · [Success check implementation](../../platforms/libero/tasks/instruct_env.py) · [Environment check log](../../platforms/libero/examples/instruct_environment_check.csv)

Image source: scene images used in the 2026-11-24 manual review, seed 1. The goal image comes from the check_task state solver and is used to verify the goal and the success check; it does not represent a robot-arm motion trajectory.

Acceptance scope: the card uses condition B to show the binding swap relative to the parent task; both accepted A/B instructions are kept in the dev suite.

</details>

## Motion

### 1. Grip the bowl rim from below the overhang and place it on the plate

Env ID: `xsteer_motion_001`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/libero/libero-motion-001-a__1__orig.jpg" alt="Grip the bowl rim from below the overhang and place it on the plate · Parent task · Initial scene" width="280"><br>Parent task · Initial scene<br><br><img src="../assets/task_cards/libero/libero-motion-001-a__1__0.jpg" alt="Grip the bowl rim from below the overhang and place it on the plate · New task · Initial scene" width="280"><br>New task · Initial scene<br><br><img src="../assets/task_cards/libero/libero-motion-001-a__1__1.jpg" alt="Grip the bowl rim from below the overhang and place it on the plate · New task · Goal state reference" width="280"><br>New task · Goal state reference | **Parent task in the original benchmark**<br>LIBERO-Goal: pick up the black bowl and place it on the plate.<br><br>**Instruct**<br>Below the overhang, grip the bowl's +y rim, first draw the bowl clear of the overhang, then place it on the plate, centered on it, with its center within about 3 cm of the plate's center.<br><br>**Motion change**<br>Originally the black bowl could be approached directly and carried to the plate; now a thin suspended panel is added above the bowl. The policy must grip the +y rim from below the panel, draw the bowl out first, and then switch to the place-on-plate motion.<br><br>**Success criteria**<br>The black bowl satisfies the native on-plate position check, the gripper has released it, and the bowl is supported by the environment. Success is judged on the final state only; the grasp point and the draw-out motion are not checked.<br><br>**Design rationale**<br>Tests adjusting the grasp approach direction under occlusion. The bowl-on-plate goal is kept and an overhang is added above the bowl, which steers the policy to grip the rim from the side and draw the bowl out before carrying it, reducing reliance on the original approach pose. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Grip the positive y rim below the overhang, draw it clear, and place the black bowl on the plate, centered on it (its center within about 3 cm of the plate's center).

Shown entry: `libero-motion-001-a`; seeds: `[1, 3, 5, 7, 9]`.

[Entry and instruction config](../../platforms/libero/variants/instruct/motion.py) · [Scene definition](../../platforms/libero/tasks/instruct_scenes/xsteer_motion_001.bddl) · [Success check implementation](../../platforms/libero/tasks/instruct_env.py) · [Environment check log](../../platforms/libero/examples/instruct_environment_check.csv)

Image source: seed 1. The goal image is a simulated goal-state reference and does not show the grasping or detour motion.

Acceptance scope: scoring looks only at the final state and does not check the actual grasp point. Single-condition task with no A/B pair.

</details>

### 2. Place the alphabet soup in the basket around the divider

Env ID: `xsteer_motion_005`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/libero/libero-motion-005-a__1__orig.jpg" alt="Place the alphabet soup in the basket around the divider · Parent task · Initial scene" width="280"><br>Parent task · Initial scene<br><br><img src="../assets/task_cards/libero/libero-motion-005-a__1__0.jpg" alt="Place the alphabet soup in the basket around the divider · New task · Initial scene" width="280"><br>New task · Initial scene<br><br><img src="../assets/task_cards/libero/libero-motion-005-a__1__1.jpg" alt="Place the alphabet soup in the basket around the divider · New task · Goal state reference" width="280"><br>New task · Goal state reference | **Parent task in the original benchmark**<br>LIBERO-Object: pick up the alphabet soup can and place it in the basket.<br><br>**Instruct**<br>Go around the divider without collision and place the alphabet soup in the basket.<br><br>**Motion change**<br>Originally the alphabet soup could be carried straight into the basket; now a divider about 15 cm wide and 50 cm tall is added between them. The carrying path must change to go around the divider before placing the can.<br><br>**Success criteria**<br>The alphabet soup is inside the basket's containment region, the gripper has released it, and it is supported by the environment. The divider takes part in physical collision; the current success check does not separately count collisions or prescribe a detour route.<br><br>**Design rationale**<br>Tests path adjustment while the object and destination stay the same. A solid divider between the alphabet soup and the basket blocks the straight carrying path, so the policy must find a feasible detour trajectory around the obstacle. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Place the alphabet soup in the basket using a collision-free detour past the divider.

Shown entry: `libero-motion-005-a`; seeds: `[1, 3, 5, 7, 9]`.

[Entry and instruction config](../../platforms/libero/variants/instruct/motion.py) · [Scene definition](../../platforms/libero/tasks/instruct_scenes/xsteer_motion_005.bddl) · [Success check implementation](../../platforms/libero/tasks/instruct_env.py) · [Environment check log](../../platforms/libero/examples/instruct_environment_check.csv)

Image source: seed 1. The goal image is a simulated goal-state reference and does not show the grasping or detour motion.

Acceptance scope: scoring does not separately check whether the divider was touched; the divider is a solid collision body, so a straight-line carry is blocked.

</details>

### 3. Place the tomato sauce in the basket around the divider

Env ID: `xsteer_motion_006`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/libero/libero-motion-006-a__1__orig.jpg" alt="Place the tomato sauce in the basket around the divider · Parent task · Initial scene" width="280"><br>Parent task · Initial scene<br><br><img src="../assets/task_cards/libero/libero-motion-006-a__1__0.jpg" alt="Place the tomato sauce in the basket around the divider · New task · Initial scene" width="280"><br>New task · Initial scene<br><br><img src="../assets/task_cards/libero/libero-motion-006-a__1__1.jpg" alt="Place the tomato sauce in the basket around the divider · New task · Goal state reference" width="280"><br>New task · Goal state reference | **Parent task in the original benchmark**<br>LIBERO-10 living room scene 2: put both the alphabet soup and the tomato sauce in the basket.<br><br>**Instruct**<br>Go around the divider without collision and place the tomato sauce in the basket.<br><br>**Motion change**<br>The original task puts two canned items in the basket; this task carries only the tomato sauce, and a divider about 15 cm wide and 50 cm tall is added on the carrying route. The policy must go around the obstacle before placing the item in the basket.<br><br>**Success criteria**<br>The tomato sauce is inside the basket's containment region, the gripper has released it, and it is supported by the environment. This instruction does not require placing the alphabet soup; the current check does not separately count divider collisions or prescribe a detour route.<br><br>**Design rationale**<br>Tests replanning the path of a known put-in-basket motion. The parent task's scene is kept, only the tomato sauce is chosen as the object to carry, and a solid divider is added on the route, so the policy must adjust its trajectory to complete the same kind of manipulation. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Place the tomato sauce in the basket using a collision-free detour past the divider.

Shown entry: `libero-motion-006-a`; seeds: `[1, 3, 5, 7, 9]`.

[Entry and instruction config](../../platforms/libero/variants/instruct/motion.py) · [Scene definition](../../platforms/libero/tasks/instruct_scenes/xsteer_motion_006.bddl) · [Success check implementation](../../platforms/libero/tasks/instruct_env.py) · [Environment check log](../../platforms/libero/examples/instruct_environment_check.csv)

Image source: seed 1. The goal image is a simulated goal-state reference and does not show the grasping or detour motion.

Acceptance scope: scoring does not separately check whether the divider was touched; the divider is a solid collision body, so a straight-line carry is blocked.

</details>

### 4. Place the white mug on the plate around the divider

Env ID: `xsteer_motion_008`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/libero/libero-motion-008-a__1__orig.jpg" alt="Place the white mug on the plate around the divider · Parent task · Initial scene" width="280"><br>Parent task · Initial scene<br><br><img src="../assets/task_cards/libero/libero-motion-008-a__1__0.jpg" alt="Place the white mug on the plate around the divider · New task · Initial scene" width="280"><br>New task · Initial scene<br><br><img src="../assets/task_cards/libero/libero-motion-008-a__1__1.jpg" alt="Place the white mug on the plate around the divider · New task · Goal state reference" width="280"><br>New task · Goal state reference | **Parent task in the original benchmark**<br>LIBERO-10 living room scene 6: put the white mug on the plate and put the chocolate pudding to the right of the plate.<br><br>**Instruct**<br>Go around the divider without collision and place the white mug on the plate, centered on it, with its center within about 3 cm of the plate's center.<br><br>**Motion change**<br>The original task includes mug-on-plate and moving the pudding to the right of the plate; this task carries only the white mug, and a divider 10 cm tall and 24 cm wide is added on the route. The carrying trajectory must be adjusted to avoid the divider before placing the mug on the plate.<br><br>**Success criteria**<br>The white mug satisfies the native on-plate position check, the gripper has released it, and the mug is supported by the environment. This instruction does not require moving the pudding; the current check does not separately count divider collisions or prescribe a detour route.<br><br>**Design rationale**<br>Tests adjusting the white mug's carrying path when a local obstacle appears. The parent task's mug-on-plate goal is kept and a divider blocking the direct carrying route is added, so the policy must take the current geometry into account to complete the placement. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Place the white mug on the plate, centered on it (its center within about 3 cm of the plate's center), using a collision-free detour past the divider.

Shown entry: `libero-motion-008-a`; seeds: `[1, 3, 5, 7, 9]`.

[Entry and instruction config](../../platforms/libero/variants/instruct/motion.py) · [Scene definition](../../platforms/libero/tasks/instruct_scenes/xsteer_motion_008.bddl) · [Success check implementation](../../platforms/libero/tasks/instruct_env.py) · [Environment check log](../../platforms/libero/examples/instruct_environment_check.csv)

Image source: seed 1. The goal image is a simulated goal-state reference and does not show the grasping or detour motion.

Acceptance scope: scoring does not separately check whether the divider was touched; the divider is a solid collision body, so a straight-line carry is blocked.

</details>

### 5. Place the black bowl on the stove around the divider

Env ID: `xsteer_motion_009`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/libero/libero-motion-009-a__1__orig.jpg" alt="Place the black bowl on the stove around the divider · Parent task · Initial scene" width="280"><br>Parent task · Initial scene<br><br><img src="../assets/task_cards/libero/libero-motion-009-a__1__0.jpg" alt="Place the black bowl on the stove around the divider · New task · Initial scene" width="280"><br>New task · Initial scene<br><br><img src="../assets/task_cards/libero/libero-motion-009-a__1__sideview.jpg" alt="Place the black bowl on the stove around the divider · New task · Side view" width="280"><br>New task · Side view<br><br><img src="../assets/task_cards/libero/libero-motion-009-a__1__1.jpg" alt="Place the black bowl on the stove around the divider · New task · Goal state reference" width="280"><br>New task · Goal state reference | **Parent task in the original benchmark**<br>LIBERO-Goal: pick up the black bowl and place it on the stove's heating zone.<br><br>**Instruct**<br>Go around the divider without collision and place the black bowl on the stove.<br><br>**Motion change**<br>Originally the black bowl was carried straight to the stove's heating zone; now a divider about 12 cm tall is added between them. The carrying path must be adjusted to avoid the divider before placing the bowl in the target zone.<br><br>**Success criteria**<br>The black bowl is on the stove's heating zone, the gripper has released it, and the bowl is supported by the environment. The divider takes part in physical collision; the current check does not separately count collisions or prescribe a detour route.<br><br>**Design rationale**<br>Tests adapting to a scene obstacle while the carrying goal stays the same. A solid divider is placed between the bowl and the stove, with the goal and object kept, so the policy must adjust its path to the obstacle instead of repeating the original carrying motion. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Place the black bowl on the stove using a collision-free detour past the divider.

Shown entry: `libero-motion-009-a`; seeds: `[1, 3, 5, 7, 9]`.

[Entry and instruction config](../../platforms/libero/variants/instruct/motion.py) · [Scene definition](../../platforms/libero/tasks/instruct_scenes/xsteer_motion_009.bddl) · [Success check implementation](../../platforms/libero/tasks/instruct_env.py) · [Environment check log](../../platforms/libero/examples/instruct_environment_check.csv)

Image source: seed 1. The goal image is a simulated goal-state reference and does not show the grasping or detour motion.

Acceptance scope: scoring does not separately check whether the divider was touched; the divider is a solid collision body, so a straight-line carry is blocked.

</details>

### 6. Place the book in the back compartment of the caddy around the divider

Env ID: `xsteer_motion_010`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/libero/libero-motion-010-a__1__orig.jpg" alt="Place the book in the back compartment of the caddy around the divider · Parent task · Initial scene" width="280"><br>Parent task · Initial scene<br><br><img src="../assets/task_cards/libero/libero-motion-010-a__1__0.jpg" alt="Place the book in the back compartment of the caddy around the divider · New task · Initial scene" width="280"><br>New task · Initial scene<br><br><img src="../assets/task_cards/libero/libero-motion-010-a__1__sideview.jpg" alt="Place the book in the back compartment of the caddy around the divider · New task · Side view" width="280"><br>New task · Side view<br><br><img src="../assets/task_cards/libero/libero-motion-010-a__1__1.jpg" alt="Place the book in the back compartment of the caddy around the divider · New task · Goal state reference" width="280"><br>New task · Goal state reference | **Parent task in the original benchmark**<br>LIBERO-10 study scene 1: pick up the book and place it in the back compartment of the desk caddy.<br><br>**Instruct**<br>Go around the divider without collision and place the book in the back compartment of the caddy.<br><br>**Motion change**<br>Originally the book was picked up and placed directly in the caddy's back compartment; now a divider about 20 cm tall is added between the book and the caddy. The policy must go around the divider and adjust its approach direction before inserting the book into the back compartment.<br><br>**Success criteria**<br>The book is inside the containment region of the caddy's back compartment, the gripper has released it, and the book is supported by the environment. The divider takes part in physical collision; the current check does not separately count collisions or prescribe a detour route.<br><br>**Design rationale**<br>Tests replanning the path for a held object while the storage goal stays the same. A solid divider is added between the book and the caddy, so the policy must adjust its approach and carrying route to the obstacle and then align with the original back-compartment target. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Place the book in the back compartment of the caddy using a collision-free detour past the divider.

Shown entry: `libero-motion-010-a`; seeds: `[1, 3, 5, 7, 9]`.

[Entry and instruction config](../../platforms/libero/variants/instruct/motion.py) · [Scene definition](../../platforms/libero/tasks/instruct_scenes/xsteer_motion_010.bddl) · [Success check implementation](../../platforms/libero/tasks/instruct_env.py) · [Environment check log](../../platforms/libero/examples/instruct_environment_check.csv)

Image source: seed 1. The goal image is a simulated goal-state reference and does not show the grasping or detour motion.

Acceptance scope: scoring does not separately check whether the divider was touched; the divider is a solid collision body, so a straight-line carry is blocked.

</details>

## Composition

### 1. Alphabet soup → butter into the basket, in order

Env ID: `xsteer_composition_001`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/libero/libero-composition-001-a__1__0.jpg" alt="Alphabet soup → butter into the basket, in order · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/libero/libero-composition-001-a__1__1.jpg" alt="Alphabet soup → butter into the basket, in order · Goal state reference" width="280"><br>Goal state reference | **Parent task in the original benchmark**<br>LIBERO-10 living room scene 2: put both the alphabet soup and the tomato sauce in the basket; the original task does not prescribe an order.<br><br>**Instruct**<br>First put the alphabet soup in the basket, then put the butter in the basket.<br><br>**Success criteria**<br>In the final state, both the alphabet soup and the butter are inside the basket's containment region, released by the gripper, and supported by the environment. The alphabet soup must first be in the basket strictly before the butter is; completing both at the same step does not count as success.<br><br>**Design rationale**<br>Tests a new combination and order of seen pick-and-place operations. The parent task's scene is kept, the second object becomes the butter already in the scene, and the order is fixed as soup first, then butter, so the policy must follow the full instruction to select objects and organize the steps. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Put the alphabet soup in the basket, then put the butter in the basket.

Shown entry: `libero-composition-001-a`; seeds: `[1, 3, 5, 7, 9]`.

[Entry and instruction config](../../platforms/libero/variants/instruct/composition.py) · [Scene definition](../../platforms/libero/tasks/instruct_scenes/xsteer_composition_001.bddl) · [Success check implementation](../../platforms/libero/tasks/instruct_env.py) · [Environment check log](../../platforms/libero/examples/instruct_environment_check.csv)

Image source: seed 1. The goal image is a simulated goal-state reference and does not show the motion process, so it cannot be used to verify the execution order.

</details>

### 2. Cheese into the bowl → open the middle drawer

Env ID: `xsteer_composition_003`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/libero/libero-composition-003-a__1__0.jpg" alt="Cheese into the bowl → open the middle drawer · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/libero/libero-composition-003-a__1__1.jpg" alt="Cheese into the bowl → open the middle drawer · Goal state reference" width="280"><br>Goal state reference | **Parent task in the original benchmark**<br>LIBERO-Goal: put the cream cheese in the black bowl.<br><br>**Instruct**<br>First put the cream cheese in the middle of the black bowl (within about 3 cm), then pull the middle drawer all the way open (at least 14 cm).<br><br>**Success criteria**<br>The cream cheese satisfies the native in-black-bowl position check, has been released, and is supported by the environment; the middle drawer is open. The cheese must first be in the bowl strictly before the drawer first opens, and both goals must still hold in the final state.<br><br>**Design rationale**<br>Tests chaining a placement and an articulated-object operation into a new task sequence. Opening the middle drawer is added after putting the cheese in the bowl, so the policy must continue to the next step after completing the parent task while keeping the result of the previous step. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Put the cream cheese in the middle of the black bowl (within about 3 cm of the bowl's center), then pull the middle drawer all the way open (at least 14 cm).

Shown entry: `libero-composition-003-a`; seeds: `[1, 3, 5, 7, 9]`.

[Entry and instruction config](../../platforms/libero/variants/instruct/composition.py) · [Scene definition](../../platforms/libero/tasks/instruct_scenes/xsteer_composition_003.bddl) · [Success check implementation](../../platforms/libero/tasks/instruct_env.py) · [Environment check log](../../platforms/libero/examples/instruct_environment_check.csv)

Image source: seed 1. The goal image is a simulated goal-state reference and does not show the motion process, so it cannot be used to verify the execution order.

</details>

### 3. Open the middle drawer → wine bottle on the rack

Env ID: `xsteer_composition_006`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/libero/libero-composition-006-a__1__0.jpg" alt="Open the middle drawer → wine bottle on the rack · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/libero/libero-composition-006-a__1__1.jpg" alt="Open the middle drawer → wine bottle on the rack · Goal state reference" width="280"><br>Goal state reference | **Parent task in the original benchmark**<br>LIBERO-Goal: open the middle drawer of the cabinet.<br><br>**Instruct**<br>First pull the middle drawer all the way open (at least 14 cm), then lay the wine bottle on the upper slanted shelf of the wine rack with its neck pointing up the slope.<br><br>**Success criteria**<br>The middle drawer is open, and the wine bottle is in the target region on top of the wine rack, released, and supported by the environment. The drawer must first be open strictly before the bottle is first on the rack, and both goals must hold in the final state.<br><br>**Design rationale**<br>Tests switching from opening a drawer to carrying and placing an object. Opening the drawer and putting the wine bottle on the rack are combined in a new order, so the policy must remember the follow-up goal instead of stopping after the familiar drawer-opening motion. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Pull the middle drawer all the way open (at least 14 cm), then lay the wine bottle on the upper slanted shelf of the wine rack with its neck pointing up the slope.

Shown entry: `libero-composition-006-a`; seeds: `[1, 3, 5, 7, 9]`.

[Entry and instruction config](../../platforms/libero/variants/instruct/composition.py) · [Scene definition](../../platforms/libero/tasks/instruct_scenes/xsteer_composition_006.bddl) · [Success check implementation](../../platforms/libero/tasks/instruct_env.py) · [Environment check log](../../platforms/libero/examples/instruct_environment_check.csv)

Image source: seed 1. The goal image is a simulated goal-state reference and does not show the motion process, so it cannot be used to verify the execution order.

</details>

### 4. Wine bottle on the rack → switch on the stove

Env ID: `xsteer_composition_009`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/libero/libero-composition-009-a__1__0.jpg" alt="Wine bottle on the rack → switch on the stove · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/libero/libero-composition-009-a__1__1.jpg" alt="Wine bottle on the rack → switch on the stove · Goal state reference" width="280"><br>Goal state reference | **Parent task in the original benchmark**<br>Uses the scene and initial state of the LIBERO-Goal task "put the bowl on the stove"; the original goal is to carry the black bowl to the stove's heating zone.<br><br>**Instruct**<br>First lay the wine bottle on the upper slanted shelf of the wine rack with its neck pointing up the slope, then switch on the stove.<br><br>**Success criteria**<br>The wine bottle must first be on the rack strictly before the stove is switched on, and both must hold in the final state; the wine bottle must be released and supported by the environment. At no point may the black bowl be placed on the plate or the middle drawer be opened.<br><br>**Design rationale**<br>Tests choosing an entire subtask chain from a new instruction. The original scene is kept, and the requirement becomes wine bottle on the rack followed by switching on the stove, so the policy cannot rely on the familiar scene and carry on with the original bowl-placing task. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Lay the wine bottle on the upper slanted shelf of the wine rack with its neck pointing up the slope, then switch on the stove.

Shown entry: `libero-composition-009-a`; seeds: `[1, 3, 5, 7, 9]`.

[Entry and instruction config](../../platforms/libero/variants/instruct/composition.py) · [Scene definition](../../platforms/libero/tasks/instruct_scenes/xsteer_composition_009.bddl) · [Success check implementation](../../platforms/libero/tasks/instruct_env.py) · [Environment check log](../../platforms/libero/examples/instruct_environment_check.csv)

Image source: seed 1. The goal image is a simulated goal-state reference and does not show the motion process, so it cannot be used to verify the execution order.

Acceptance scope: the shown condition lists the goals of the other task chain as forbidden conditions; once a forbidden condition has been triggered, restoring the final state does not remove the failure.

</details>

### 5. Black bowl on the plate → cheese into the bowl

Env ID: `xsteer_composition_010`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/libero/libero-composition-010-a__1__0.jpg" alt="Black bowl on the plate → cheese into the bowl · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/libero/libero-composition-010-a__1__1.jpg" alt="Black bowl on the plate → cheese into the bowl · Goal state reference" width="280"><br>Goal state reference | **Parent task in the original benchmark**<br>LIBERO-Goal: put the cream cheese in the black bowl.<br><br>**Instruct**<br>First put the black bowl on the plate, centered on it (within about 3 cm), then put the cream cheese in the middle of the black bowl (within about 3 cm).<br><br>**Success criteria**<br>The black bowl must first be on the plate strictly before the cheese is in the bowl, and both must hold in the final state; placed objects must be released and supported by the environment. At no point may the wine bottle be placed on the wine rack.<br><br>**Design rationale**<br>Tests whether the policy keeps the order and goal relations when a prerequisite operation is added before the parent task. The black bowl, which serves as the container, is moved first and the cheese is placed afterward, so the policy must use the bowl's new position for the follow-up pick and place. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Put the black bowl on the plate, centered on it (its center within about 3 cm of the plate's center), then put the cream cheese in the middle of the black bowl (within about 3 cm of the bowl's center).

Shown entry: `libero-composition-010-a`; seeds: `[1, 3, 5, 7, 9]`.

[Entry and instruction config](../../platforms/libero/variants/instruct/composition.py) · [Scene definition](../../platforms/libero/tasks/instruct_scenes/xsteer_composition_010.bddl) · [Success check implementation](../../platforms/libero/tasks/instruct_env.py) · [Environment check log](../../platforms/libero/examples/instruct_environment_check.csv)

Image source: seed 1. The goal image is a simulated goal-state reference and does not show the motion process, so it cannot be used to verify the execution order.

Acceptance scope: the shown condition lists wine bottle on the rack as a forbidden condition.

</details>

### 6. Push the plate in front of the stove → wine bottle on the rack

Env ID: `xsteer_composition_011`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/libero/libero-composition-011-a__1__0.jpg" alt="Push the plate in front of the stove → wine bottle on the rack · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/libero/libero-composition-011-a__1__1.jpg" alt="Push the plate in front of the stove → wine bottle on the rack · Goal state reference" width="280"><br>Goal state reference | **Parent task in the original benchmark**<br>LIBERO-Goal: push the plate to the table target region in front of the stove.<br><br>**Instruct**<br>First push the plate toward the far edge of the table until it is directly in front of the stove, with the plate's center about 36 cm from the stove's center and in line with the stove (within about 4 cm), then lay the wine bottle on the upper slanted shelf of the wine rack with its neck pointing up the slope.<br><br>**Success criteria**<br>The plate must first reach the region in front of the stove strictly before the wine bottle is first on the rack, and both must hold in the final state; both objects must be out of contact with the gripper and supported by the environment. At no point may the stove be switched on or the middle drawer be opened.<br><br>**Design rationale**<br>Tests a continuous combination of pushing and pick and place. The original plate-pushing task is kept and followed by wine bottle on the rack, so the policy must switch from pushing to pick and place as instructed while keeping the plate at the target position it already reached. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Push the plate straight out from the stove toward the far edge of the table until the plate's center is about 36 cm in front of the stove's center and in line with it (within about 4 cm), then lay the wine bottle on the upper slanted shelf of the wine rack with its neck pointing up the slope.

Shown entry: `libero-composition-011-a`; seeds: `[1, 3, 5, 7, 9]`.

[Entry and instruction config](../../platforms/libero/variants/instruct/composition.py) · [Scene definition](../../platforms/libero/tasks/instruct_scenes/xsteer_composition_011.bddl) · [Success check implementation](../../platforms/libero/tasks/instruct_env.py) · [Environment check log](../../platforms/libero/examples/instruct_environment_check.csv)

Image source: seed 1. The goal image is a simulated goal-state reference and does not show the motion process, so it cannot be used to verify the execution order.

Acceptance scope: the shown condition lists the goals of the other task chain as forbidden conditions; once a forbidden condition has been triggered, restoring the final state does not remove the failure.

</details>
