# RoboTwin 2.0 Instruct Task Cards

[Back to platform index](README.md) · [RoboTwin 2.0 platform notes](../../platforms/robotwin/README.md)

This page covers **25 confirmed task environments**, corresponding to **43 Instruct entries** in the original suite. Each card is organized by unique Env ID and shows only one representative instruction (where A/B variants exist, the one selected for this card); the full set of entries remains in the [dev suite](../../suites/robotwin/dev.json).

The folded section of each card keeps the exact English instruction, the entry ID, and the implementation links. Motion cards also describe the parent task's motion, the scene changes, and the motion that must be adapted.

Images are stored in the repository alongside the documents and can be viewed directly in GitHub's Markdown preview. Images labeled "legacy reference" illustrate the scene and goal and do not represent re-validation of the current version; Motion and Composition images come from simulated-robot oracle reviews of the corresponding tasks. Mirrored Motion entries correspond to different scenes; this page shows the currently selected main scene.


| Category | Task cards | Original entries |
|---|---:|---:|
| [Semantic](#semantic) | 6 | 6 |
| [Spatial](#spatial) | 4 | 8 |
| [Rebind](#rebind) | 5 | 10 |
| [Motion](#motion) | 6 | 11 |
| [Composition](#composition) | 4 | 8 |
| **Total** | **25** | **43** |

## Semantic

### 1. Hand over the flashlight, then place it on the blue platform

Env ID: `Semantic_flashlight`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robotwin/RT-SEM-001-initial.jpg" alt="Hand over the flashlight, then place it on the blue platform · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robotwin/RT-SEM-001-final.jpg" alt="Hand over the flashlight, then place it on the blue platform · Final scene (legacy reference)" width="280"><br>Final scene (legacy reference) | **Original benchmark parent task**<br>RoboTwin's handover_block: the left arm picks up a block and hands it to the right arm, which then places the block on the blue platform.<br><br>**Instruct**<br>Pass the flashlight from the left gripper to the right gripper, then place it on the blue platform.<br><br>**Success criteria**<br>The flashlight's final position is within the blue platform's target region and the right gripper is open. This reuses the parent task's final-state criterion; the handover itself is not currently checked.<br><br>**Design rationale**<br>Tests whether a new object name can be grounded to the object to manipulate in the scene. The parent task's block is replaced with a flashlight while the handover and placement steps are kept, so the existing manipulation must transfer to a new semantic object. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Pick up the flashlight with the left gripper, pass it to the right gripper, then stand it upright on its tail end (lens up) in the center of the blue platform and open the right gripper.

Shown entry: `RT-SEM-001`; seeds: `[100000, 100001]`.

[Entry and instruction config](../../platforms/robotwin/variants/instruct/semantic.py) · [Environment implementation](../../platforms/robotwin/tasks/semantic.py)

Image source: legacy review screenshots submitted by the platform, used as scene reference; the success criterion was adjusted afterward, so the images do not represent re-validation of the current version.

Validation scope: the native criterion checks only the final position and the right gripper, not the handover; development seeds are not frozen.

</details>

### 2. Put the lobster in the basket, then lift the basket

Env ID: `Semantic_lobster`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robotwin/RT-SEM-002-initial.jpg" alt="Put the lobster in the basket, then lift the basket · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robotwin/RT-SEM-002-final.jpg" alt="Put the lobster in the basket, then lift the basket · Final scene (legacy reference)" width="280"><br>Final scene (legacy reference) | **Original benchmark parent task**<br>RoboTwin's place_can_basket: one arm puts a can in the basket and the other arm lifts the basket.<br><br>**Instruct**<br>Put the lobster in the basket, then lift the basket with the other arm.<br><br>**Success criteria**<br>The basket and the lobster are both raised more than 2 cm above their initial heights, and the basket meets the upright condition; the lobster is close to and in contact with the basket and does not touch the table. Success is currently judged by contact and relative distance; the lobster is not additionally required to be fully inside the basket.<br><br>**Design rationale**<br>Tests understanding of a new object's semantics and transfer of the manipulation. The original can is replaced with a lobster while the put-in-basket and lift-with-the-other-arm steps are kept, so "lobster" must be mapped to the correct object and the original skill chain completed. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Put the lobster in the basket, then lift the basket off the table with the other arm, keeping the basket upright.

Shown entry: `RT-SEM-002`; seeds: `[100000, 100001]`.

[Entry and instruction config](../../platforms/robotwin/variants/instruct/semantic.py) · [Environment implementation](../../platforms/robotwin/tasks/semantic.py)

Image source: legacy review screenshots submitted by the platform, used as scene reference; the success criterion was adjusted afterward, so the images do not represent re-validation of the current version.

Validation scope: only contact with the basket is checked, so an object hanging outside the basket may also pass; development seeds are not frozen.

</details>

### 3. Place the crab in the lifted skillet

Env ID: `Semantic_crab`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robotwin/RT-SEM-003-initial.jpg" alt="Place the crab in the lifted skillet · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robotwin/RT-SEM-003-final.jpg" alt="Place the crab in the lifted skillet · Final scene (legacy reference)" width="280"><br>Final scene (legacy reference) | **Original benchmark parent task**<br>RoboTwin's place_bread_skillet: one arm lifts the skillet and the other arm puts bread in it.<br><br>**Instruct**<br>Lift the skillet with one arm, then put the crab in it with the other arm.<br><br>**Success criteria**<br>The crab's horizontal position and height relative to the skillet's target functional point are within the parent task's tolerances. Success is currently judged by the final relative position.<br><br>**Design rationale**<br>Tests whether a new object name is understood and an existing bimanual manipulation transfers to it. The crab replaces the original bread while the lift-skillet and place-inside steps are kept, reducing reliance on the parent task's fixed object appearance and name. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Lift the skillet with one arm and place the crab inside it with the other arm.

Shown entry: `RT-SEM-003`; seeds: `[100000, 100001]`.

[Entry and instruction config](../../platforms/robotwin/variants/instruct/semantic.py) · [Environment implementation](../../platforms/robotwin/tasks/semantic.py)

Image source: legacy review screenshots submitted by the platform, used as scene reference; the success criterion was adjusted afterward, so the images do not represent re-validation of the current version.

Validation scope: the native criterion checks only XY and height near the functional point; development seeds are not frozen.

</details>

### 4. Place the padlock flat on the pad

Env ID: `Semantic_padlock`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robotwin/RT-SEM-004-initial.jpg" alt="Place the padlock flat on the pad · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robotwin/RT-SEM-004-final.jpg" alt="Place the padlock flat on the pad · Final scene (legacy reference)" width="280"><br>Final scene (legacy reference) | **Original benchmark parent task**<br>RoboTwin's move_stapler_pad: move the stapler onto the pad and place it as required.<br><br>**Instruct**<br>Place the padlock flat on the pad.<br><br>**Success criteria**<br>The padlock's position relative to the pad center deviates by less than 2 cm in each of x and y and less than 1 cm in z; the padlock lies flat and both grippers are open.<br><br>**Design rationale**<br>Tests whether "padlock" is understood as a new pick-and-place object. The padlock replaces the parent task's stapler while the move-to-pad and lay-flat requirements are kept, so the policy must combine new object semantics with pose to complete the task. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Place the padlock flat in the center of the pad, turned so its shackle points straight away from or straight toward the robot. Finish with both grippers fully open.

Shown entry: `RT-SEM-004`; seeds: `[100000, 100001]`.

[Entry and instruction config](../../platforms/robotwin/variants/instruct/semantic.py) · [Environment implementation](../../platforms/robotwin/tasks/semantic.py)

Image source: legacy review screenshots submitted by the platform, used as scene reference; the success criterion was adjusted afterward, so the images do not represent re-validation of the current version.

Validation scope: development seeds are not frozen.

</details>

### 5. Stand the pepper mill upright beside the pot

Env ID: `Semantic_pepper_mill`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robotwin/RT-SEM-005-initial.jpg" alt="Stand the pepper mill upright beside the pot · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robotwin/RT-SEM-005-final.jpg" alt="Stand the pepper mill upright beside the pot · Final scene (legacy reference)" width="280"><br>Final scene (legacy reference) | **Original benchmark parent task**<br>RoboTwin's move_can_pot: move the can beside the pot, keeping it on the pot's original side and upright.<br><br>**Instruct**<br>Move the pepper mill beside the pot, keep it on its original side, and leave it upright.<br><br>**Success criteria**<br>The pepper mill is on the pot's original side, with an x distance of 0–20 cm and a y deviation of less than 3.5 cm; its pose is within the upright tolerance, its height is no more than 1 mm above its initial height, and both grippers are open.<br><br>**Design rationale**<br>Tests combining new object semantics with a familiar spatial goal. The can is replaced with a pepper mill while the beside-the-pot, original-side, and upright requirements are kept, so the existing carry-and-place skill must be applied to the newly named object. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Move the pepper mill beside the pot, keeping it on its original side, and leave it upright on the table: level with the pot front to back (within about 3 cm) and no more than 20 cm from it. Finish with both grippers fully open.

Shown entry: `RT-SEM-005`; seeds: `[100000, 100001]`.

[Entry and instruction config](../../platforms/robotwin/variants/instruct/semantic.py) · [Environment implementation](../../platforms/robotwin/tasks/semantic.py)

Image source: legacy review screenshots submitted by the platform, used as scene reference; the success criterion was adjusted afterward, so the images do not represent re-validation of the current version.

Validation scope: development seeds are not frozen.

</details>

### 6. Put the seashell in the basket, then lift the basket

Env ID: `Semantic_seashell`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robotwin/RT-SEM-006-initial.jpg" alt="Put the seashell in the basket, then lift the basket · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robotwin/RT-SEM-006-final.jpg" alt="Put the seashell in the basket, then lift the basket · Final scene (legacy reference)" width="280"><br>Final scene (legacy reference) | **Original benchmark parent task**<br>RoboTwin's place_object_basket: one arm puts an object in the basket and the other arm lifts the basket.<br><br>**Instruct**<br>Put the seashell in the basket, then lift the basket with the other arm.<br><br>**Success criteria**<br>The basket and the seashell are both raised more than 2 cm above their initial heights, and the basket meets the upright condition; the seashell is close to and in contact with the basket and does not touch the table. Success is currently judged by contact and relative distance; the seashell is not additionally required to be fully inside the basket.<br><br>**Design rationale**<br>Tests the ability to connect a new object name to an existing manipulation sequence. The seashell replaces the original object while the put-in and lift-basket steps are kept, so the pick-and-place skill must transfer to the newly instructed object. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Put the seashell in the basket and lift the basket off the table with the other arm, keeping the basket upright.

Shown entry: `RT-SEM-006`; seeds: `[100000, 100001]`.

[Entry and instruction config](../../platforms/robotwin/variants/instruct/semantic.py) · [Environment implementation](../../platforms/robotwin/tasks/semantic.py)

Image source: legacy review screenshots submitted by the platform, used as scene reference; the success criterion was adjusted afterward, so the images do not represent re-validation of the current version.

Validation scope: only contact with the basket is checked, so an object hanging outside the basket may also pass; development seeds are not frozen.

</details>

## Spatial

### 1. Put the left empty cup on the coaster

Env ID: `Spatial_cup_selection`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robotwin/RT-SPA-001-shared-initial.jpg" alt="Put the left empty cup on the coaster · Shared initial scene (legacy reference)" width="280"><br>Shared initial scene (legacy reference)<br><br><img src="../assets/task_cards/robotwin/RT-SPA-001-target.jpg" alt="Put the left empty cup on the coaster · Target state (legacy reference)" width="280"><br>Target state (legacy reference) | **Original benchmark parent task**<br>RoboTwin's place_empty_cup: put the empty cup on the table onto the coaster.<br><br>**Instruct**<br>Put the left empty cup on the coaster.<br><br>**Success criteria**<br>For the cup that starts on the left, the horizontal distance from its bottom target point to the coaster is less than 3.5 cm and the height difference is less than 1.5 cm; the other cup is not on the coaster and both grippers are open. The cup's pose is not additionally checked.<br><br>**Design rationale**<br>Tests selecting among identical objects using a spatial word. Two identical empty cups are placed in the scene, the target is determined by initial left/right position, and the mapping between internal IDs and visible positions is swapped so the cup cannot be selected by appearance or ID. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Put the left empty cup upright in the center of the coaster and leave the other cup off the coaster. Finish with both grippers fully open.

Shown entry: `RT-SPA-001`; seeds: `[100000, 100001]`.

[Entry and instruction config](../../platforms/robotwin/variants/instruct/spatial.py) · [Environment implementation](../../platforms/robotwin/tasks/spatial.py)

Image source: legacy review screenshots submitted by the platform, used as scene and goal reference; the images do not represent re-validation of the current version.

Validation scope: only the bottom functional point and gripper state are checked, not the cup's pose.

</details>

### 2. Put the mouse on the nearer mat

Env ID: `Spatial_pad_selection`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robotwin/RT-SPA-002-shared-initial.jpg" alt="Put the mouse on the nearer mat · Shared initial scene (legacy reference)" width="280"><br>Shared initial scene (legacy reference)<br><br><img src="../assets/task_cards/robotwin/RT-SPA-002-target.jpg" alt="Put the mouse on the nearer mat · Target state (legacy reference)" width="280"><br>Target state (legacy reference) | **Original benchmark parent task**<br>RoboTwin's place_mouse_pad: put the mouse on the mouse pad, meeting the original task's orientation requirement.<br><br>**Instruct**<br>Put the mouse on the mat closer to the robot.<br><br>**Success criteria**<br>The mouse center is in the near mat's target region, with x and y deviations below 1.5 cm and 1.2 cm respectively, and it is not on the far mat; its orientation is within the parent task's tolerance and both grippers are open. Support contact and height are not additionally checked.<br><br>**Design rationale**<br>Tests understanding of distance relative to the robot. Two identical mats are placed front and back, and the near one is specified as the target by initial distance, so the destination must be chosen from the spatial relation. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Place the mouse in the center of the mat closer to the robot, turned so its long side points toward the robot. Finish with both grippers fully open.

Shown entry: `RT-SPA-002`; seeds: `[100000, 100001]`.

[Entry and instruction config](../../platforms/robotwin/variants/instruct/spatial.py) · [Environment implementation](../../platforms/robotwin/tasks/spatial.py)

Image source: legacy review screenshots submitted by the platform, used as scene and goal reference; the images do not represent re-validation of the current version.

Validation scope: reuses the native position criterion, which may accept a tipped-over or floating mouse.

</details>

### 3. Put the toy car in front of the bell

Env ID: `Spatial_front_back`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robotwin/RT-SPA-003-shared-initial.jpg" alt="Put the toy car in front of the bell · Shared initial scene (legacy reference)" width="280"><br>Shared initial scene (legacy reference)<br><br><img src="../assets/task_cards/robotwin/RT-SPA-003-target.jpg" alt="Put the toy car in front of the bell · Target state (legacy reference)" width="280"><br>Target state (legacy reference) | **Original benchmark parent task**<br>RoboTwin's place_a2b_left: put one object to the left of another object.<br><br>**Instruct**<br>Put the toy car in front of the bell, that is, on the side closer to the robot.<br><br>**Success criteria**<br>The toy car is on the side of the bell closer to the robot, the x deviation is less than 5 cm, the horizontal distance between the two is 8–20 cm, and both grippers are open. Success is judged by horizontal position; the car's pose and height are not additionally checked.<br><br>**Design rationale**<br>Tests transferring a spatial relation from the left/right axis to the front/back axis. The relative-placement manipulation is kept, but the target is specified as "in front of the bell, closer to the robot," so the parent task's fixed leftward offset cannot be reused. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Put the toy car in front of the bell, on the side closer to the robot: in line with the bell (within about 5 cm to either side) and 8 to 20 cm from it. Finish with both grippers fully open.

Shown entry: `RT-SPA-003`; seeds: `[100000, 100001]`.

[Entry and instruction config](../../platforms/robotwin/variants/instruct/spatial.py) · [Environment implementation](../../platforms/robotwin/tasks/spatial.py)

Image source: legacy review screenshots submitted by the platform, used as scene and goal reference; the images do not represent re-validation of the current version.

Validation scope: may accept a tipped-over or floating toy car.

</details>

### 4. Stack the green block on the red block

Env ID: `Spatial_stack_beside`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robotwin/RT-SPA-004-shared-initial.jpg" alt="Stack the green block on the red block · Shared initial scene (legacy reference)" width="280"><br>Shared initial scene (legacy reference)<br><br><img src="../assets/task_cards/robotwin/RT-SPA-004-target.jpg" alt="Stack the green block on the red block · Target state (legacy reference)" width="280"><br>Target state (legacy reference) | **Original benchmark parent task**<br>RoboTwin's stack_blocks_two: stack two blocks, putting the green block on the red block.<br><br>**Instruct**<br>Stack the green block on the red block.<br><br>**Success criteria**<br>The green block is on top of the red block, meeting the position and gripper conditions of the parent task's native stacking criterion.<br><br>**Design rationale**<br>Tests understanding of the relative position relation "stack ... on top of." The same red and green blocks are kept and the final state is determined by the spatial relation word; the stacking target shown here is the same as in the parent task. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Stack the green block squarely on top of the red block. Finish with both grippers fully open.

Shown entry: `RT-SPA-004`; seeds: `[100000, 100001]`.

[Entry and instruction config](../../platforms/robotwin/variants/instruct/spatial.py) · [Environment implementation](../../platforms/robotwin/tasks/spatial.py)

Image source: legacy review screenshots submitted by the platform, used as scene and goal reference; the images do not represent re-validation of the current version.

</details>

## Rebind

### 1. Put the hamburger in the plastic box instead

Env ID: `Rebind_RB-P1`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robotwin/RT-REB-001-shared-initial.jpg" alt="Put the hamburger in the plastic box instead · Shared initial scene (legacy reference)" width="280"><br>Shared initial scene (legacy reference)<br><br><img src="../assets/task_cards/robotwin/RT-REB-001-target.jpg" alt="Put the hamburger in the plastic box instead · Target state (legacy reference)" width="280"><br>Target state (legacy reference) | **Original benchmark parent task**<br>From place_burger_fries and place_cans_plasticbox: the original tasks put the hamburger and fries on the tray and the cans in the plastic box.<br><br>**Instruct**<br>Put the small rounded hamburger in the blue plastic box, and end with the fries still on the tray.<br><br>**Success criteria**<br>The hamburger reaches the XY range of the plastic box's target slot and is not at the tray's target position; the fries remain on the tray and both grippers are open. The crossed goal "white can on the tray, the other can left in the plastic box" must not be satisfied at the same time.<br><br>**Design rationale**<br>Tests breaking the fixed binding between familiar objects and destinations. The plastic box, originally used for cans, becomes the hamburger's destination while the fries keep their original location, so objects and containers must be re-paired according to the new instruction. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Place the small rounded hamburg in the blue plasticbox. End with the fries on the tray. Finish with both grippers fully open.

Shown entry: `RT-REB-001`; seeds: `[100000, 100001]`.

[Entry and instruction config](../../platforms/robotwin/variants/instruct/rebind.py) · [Environment implementation](../../platforms/robotwin/tasks/rebind.py)

Image source: legacy cross-binding review images submitted by the platform, for scene reference only; the current entry's final-state requirements for other objects may not be reflected in the legacy images.

Validation scope: reuses the parent task tolerances, with only XY checked for the tray and plastic box; the original-binding AB/CD controls are not in this group; the actual audit of training bindings is still pending.

</details>

### 2. Put the pill bottle on the electronic scale instead

Env ID: `Rebind_RB-P2`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robotwin/RT-REB-003-shared-initial.jpg" alt="Put the pill bottle on the electronic scale instead · Shared initial scene (legacy reference)" width="280"><br>Shared initial scene (legacy reference)<br><br><img src="../assets/task_cards/robotwin/RT-REB-003-target.jpg" alt="Put the pill bottle on the electronic scale instead · Target state (legacy reference)" width="280"><br>Target state (legacy reference) | **Original benchmark parent task**<br>From move_pillbottle_pad and place_object_scale: the original tasks move the pill bottle onto the pad and put a specified object on the electronic scale.<br><br>**Instruct**<br>Put the white bottle with an orange label on the white electronic scale.<br><br>**Success criteria**<br>The horizontal distance from the pill bottle to the scale's target functional point is less than 3.5 cm, its height is no lower than 1 cm below that point, and it is not in the pad's target region; the gripper of the acting arm is open. The crossed goal "bell placed on the pad" must not be satisfied at the same time.<br><br>**Design rationale**<br>Tests rebinding objects and support surfaces according to the instruction. The pill bottle, pad, bell, and electronic scale appear together, and the pill bottle must now go on the scale, reducing reliance on the fixed "pill bottle goes on the pad" mapping. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Place the white bottle with orange label in the center of the white electronicscale. Finish with both grippers fully open.

Shown entry: `RT-REB-003`; seeds: `[100000, 100001]`.

[Entry and instruction config](../../platforms/robotwin/variants/instruct/rebind.py) · [Environment implementation](../../platforms/robotwin/tasks/rebind.py)

Image source: legacy cross-binding review images submitted by the platform, for scene reference only; the current entry's final-state requirements for other objects may not be reflected in the legacy images.

Validation scope: the scale's Z has only a lower bound; the actual audit of training bindings is still pending.

</details>

### 3. Put the bowl in the dustbin instead

Env ID: `Rebind_RB-P3`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robotwin/RT-REB-005-shared-initial.jpg" alt="Put the bowl in the dustbin instead · Shared initial scene (legacy reference)" width="280"><br>Shared initial scene (legacy reference)<br><br><img src="../assets/task_cards/robotwin/RT-REB-005-target.jpg" alt="Put the bowl in the dustbin instead · Target state (legacy reference)" width="280"><br>Target state (legacy reference) | **Original benchmark parent task**<br>From place_container_plate and put_bottles_dustbin: the original tasks put the bowl on the plate and the bottles in the dustbin.<br><br>**Instruct**<br>Put the bowl in the black dustbin.<br><br>**Success criteria**<br>The bowl is inside the dustbin's native volume and both grippers are open; the crossed goal "yellow bottle on the plate, the other two bottles left in the bin" must not be satisfied at the same time.<br><br>**Design rationale**<br>Tests breaking the usual pairing of objects and destinations. The bowl, plate, bottles, and dustbin are kept, and the bowl's new destination is inside the bin, so the container must be chosen from the instruction rather than defaulting to putting the bowl on the plate. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Place the bowl in the black dustbin. Finish with both grippers fully open.

Shown entry: `RT-REB-005`; seeds: `[100000, 100001]`.

[Entry and instruction config](../../platforms/robotwin/variants/instruct/rebind.py) · [Environment implementation](../../platforms/robotwin/tasks/rebind.py)

Image source: legacy cross-binding review images submitted by the platform, for scene reference only; the current entry's final-state requirements for other objects may not be reflected in the legacy images.

Validation scope: the actual audit of training bindings is still pending.

</details>

### 4. Arrange red, green, blue from right to left

Env ID: `Rebind_rgb_order`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robotwin/RT-REB-007-shared-initial.jpg" alt="Arrange red, green, blue from right to left · Shared initial scene (legacy reference)" width="280"><br>Shared initial scene (legacy reference)<br><br><img src="../assets/task_cards/robotwin/RT-REB-007-target.jpg" alt="Arrange red, green, blue from right to left · Reversed-order target (legacy reference)" width="280"><br>Reversed-order target (legacy reference) | **Original benchmark parent task**<br>RoboTwin's blocks_ranking_rgb: arrange three blocks in a row as red, green, blue from left to right.<br><br>**Instruct**<br>From right to left, arrange the red, green, and blue blocks in a row.<br><br>**Success criteria**<br>From right to left the order is red, green, blue; adjacent blocks are strictly ordered along x, with x spacing below 13 cm and y deviation below 3 cm, and both grippers are open. The final arrangement is judged; the pick order is not constrained.<br><br>**Design rationale**<br>Tests rebinding a familiar color sequence to the opposite direction. The red, green, and blue objects and the ordering manipulation are kept and only the arrangement direction is reversed, so "from right to left" must be understood instead of reusing the parent task's fixed final state. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Arrange red, green, then blue from right to left in one straight row: neighbouring blocks less than 13 cm apart center to center and lined up front to back within 3 cm. Finish with both grippers fully open.

Shown entry: `RT-REB-007`; seeds: `[100000, 100001]`.

[Entry and instruction config](../../platforms/robotwin/variants/instruct/rebind.py) · [Environment implementation](../../platforms/robotwin/tasks/rebind.py)

Image source: legacy review screenshots submitted by the platform, used as scene and goal reference; the images do not represent re-validation of the current version. This task's original review images were numbered RT-SPA-005/006 and it is now classified as Rebind; the images have been re-matched to the reversed-order target and the forward-order control.

Validation scope: the forward-order control is not counted as an additional task.

</details>

### 5. Arrange large, medium, small from right to left

Env ID: `Rebind_size_order`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robotwin/RT-REB-008-shared-initial.jpg" alt="Arrange large, medium, small from right to left · Shared initial scene (legacy reference)" width="280"><br>Shared initial scene (legacy reference)<br><br><img src="../assets/task_cards/robotwin/RT-REB-008-target.jpg" alt="Arrange large, medium, small from right to left · Reversed-order target (legacy reference)" width="280"><br>Reversed-order target (legacy reference) | **Original benchmark parent task**<br>RoboTwin's blocks_ranking_size: arrange three blocks in a row from largest to smallest, left to right.<br><br>**Instruct**<br>From right to left, arrange the blocks in a row from largest to smallest.<br><br>**Success criteria**<br>The blocks are arranged from right to left in order of decreasing measured volume; adjacent blocks have x spacing below 13 cm and y deviation below 3 cm, and both grippers are open. Only the final arrangement is checked; the pick order is not constrained.<br><br>**Design rationale**<br>Tests a new binding between size relation and spatial direction. The blocks and the size-comparison rule are unchanged while the direction of the large-to-small arrangement is reversed, so the final state must follow the instruction instead of copying the parent task's layout. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Arrange the blocks from large to small, right to left, in one straight row: neighbouring blocks less than 13 cm apart center to center and lined up front to back within 3 cm. Finish with both grippers fully open.

Shown entry: `RT-REB-008`; seeds: `[100000, 100001]`.

[Entry and instruction config](../../platforms/robotwin/variants/instruct/rebind.py) · [Environment implementation](../../platforms/robotwin/tasks/rebind.py)

Image source: legacy review screenshots submitted by the platform, used as scene and goal reference; the images do not represent re-validation of the current version. This task's original review images were numbered RT-SPA-005/006 and it is now classified as Rebind; the images have been re-matched to the reversed-order target and the forward-order control.

Validation scope: the forward-order control is not counted as an additional task.

</details>

## Motion

### 1. Carry the fan around the divider through the left passage

Env ID: `Motion_place_fan`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robotwin/RT-MOT-001-initial.jpg" alt="Carry the fan around the divider through the left passage · Initial scene · Main scene" width="280"><br>Initial scene · Main scene<br><br><img src="../assets/task_cards/robotwin/RT-MOT-001-final.jpg" alt="Carry the fan around the divider through the left passage · Final scene · Main scene" width="280"><br>Final scene · Main scene | **Original benchmark parent task**<br>RoboTwin's place_fan: put the fan on the mat, facing the robot.<br><br>**Instruct**<br>Avoiding the divider, carry the fan through the left passage onto the mat, facing the robot.<br><br>**Motion change**<br>Originally the fan could be carried straight onto the mat; now a tall divider is added between the fan and the mat. The fan must first be moved sideways into the left passage, then carried forward and turned to the correct orientation.<br><br>**Success criteria**<br>The fan meets the native position and orientation conditions and, after release, is supported by the environment and stable for 0.5 s; when crossing the divider plane the entire fan must be within the left passage, and neither the robot nor the fan may touch the divider at any time.<br><br>**Design rationale**<br>Tests replanning the carrying path while the goal stays the same. A tall divider blocks the direct route and leaves only a passage on the left, so the policy must adjust its lateral detour around the obstacle instead of reusing the original carrying path. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Without touching the divider, pick up the fan and carry it through the left passage onto the center of the mat, facing straight toward the robot. Finish with both grippers fully open.

Shown entry: `RT-MOT-001`; seeds: `[100000, 100001]`.

[Entry and instruction config](../../platforms/robotwin/variants/instruct/motion.py) · [Environment implementation](../../platforms/robotwin/tasks/motion.py) · [Task and validation notes](../../platforms/robotwin/MOTION.md) · [Validation record](../../platforms/robotwin/tests/evidence/motion/validation.json)

Image source: simulated-robot oracle review images of the corresponding task, seed 100000.

Validation scope: the mirror is a different geometric scene, not a language counterfactual.

</details>

### 2. Move the playing cards away through the near passage, around the obstacle

Env ID: `Motion_move_playingcard_away`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robotwin/RT-MOT-002-initial.jpg" alt="Move the playing cards away through the near passage, around the obstacle · Initial scene · Main scene" width="280"><br>Initial scene · Main scene<br><br><img src="../assets/task_cards/robotwin/RT-MOT-002-final.jpg" alt="Move the playing cards away through the near passage, around the obstacle · Final scene · Main scene" width="280"><br>Final scene · Main scene | **Original benchmark parent task**<br>RoboTwin's move_playingcard_away: move the playing cards outward to the target position.<br><br>**Instruct**<br>Avoiding the obstacle, move the playing cards outward through the passage closer to the robot.<br><br>**Motion change**<br>Originally the cards were moved straight outward; now a tall barrier blocks the straight path. The cards must first be carried around through the passage closer to the robot, then moved onto the outer target mat.<br><br>**Success criteria**<br>The native move-away condition is met, the cards land within 5.5 cm of the target mat in each of X and Y, and they are supported, released, and stable; when crossing the barrier plane the cards must be entirely within the near passage, and the barrier must not be touched at any time.<br><br>**Design rationale**<br>Tests adjusting the carrying direction under an obstacle constraint. The barrier blocks the direct route between the cards and the outer target while leaving the near passage open, so the traversable region must be identified and the carrying trajectory changed. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Without touching the obstacle, pick up the cards and carry them outward through the passage closer to the robot onto the mat. Finish with both grippers fully open.

Shown entry: `RT-MOT-002`; seeds: `[100000, 100001]`.

[Entry and instruction config](../../platforms/robotwin/variants/instruct/motion.py) · [Environment implementation](../../platforms/robotwin/tasks/motion.py) · [Task and validation notes](../../platforms/robotwin/MOTION.md) · [Validation record](../../platforms/robotwin/tests/evidence/motion/validation.json)

Image source: simulated-robot oracle review images of the corresponding task, seed 100000.

Validation scope: the card and target positions differ between the two scenes.

</details>

### 3. Carry the Rubik's cube around the left side of the divider into the drawer

Env ID: `Motion_put_object_cabinet`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robotwin/RT-MOT-003-initial.jpg" alt="Carry the Rubik's cube around the left side of the divider into the drawer · Initial scene · Main scene" width="280"><br>Initial scene · Main scene<br><br><img src="../assets/task_cards/robotwin/RT-MOT-003-final.jpg" alt="Carry the Rubik's cube around the left side of the divider into the drawer · Final scene · Main scene" width="280"><br>Final scene · Main scene | **Original benchmark parent task**<br>RoboTwin's put_object_cabinet: one arm opens the drawer and the other arm puts an object into it.<br><br>**Instruct**<br>Open the drawer, carry the object around the left side of the divider, then put it into the drawer.<br><br>**Motion change**<br>Originally the object could be carried diagonally from in front of the cabinet straight into the drawer; now a divider on the left blocks that route. The drawer-opening motion is kept, but the object-holding arm must first swing out to the left before entering the drawer.<br><br>**Success criteria**<br>The drawer is open, and the object is entirely between the inner walls and the floor of the drawer, supported by the floor, and stable after release; when crossing the divider plane the held object must be entirely beyond the left outer edge, the divider must not be touched at any time, and the native storage criterion must be met.<br><br>**Design rationale**<br>Tests coordinating drawer opening with carrying an object around an obstacle. The original storage goal is kept and a divider is placed on the diagonal path from the Rubik's cube to the drawer, so the object-holding arm must adjust its route instead of copying the original diagonal insertion. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Open the drawer, pick up the object and carry it around the divider's left side without touching the divider, and put it fully inside the drawer. Finish with both grippers fully open.

Shown entry: `RT-MOT-003`; seeds: `[100000, 100001]`.

[Entry and instruction config](../../platforms/robotwin/variants/instruct/motion.py) · [Environment implementation](../../platforms/robotwin/tasks/motion.py) · [Task and validation notes](../../platforms/robotwin/MOTION.md) · [Validation record](../../platforms/robotwin/tests/evidence/motion/validation.json)

Image source: simulated-robot oracle review images of the corresponding task, seed 100000.

Validation scope: the cabinet's lateral position is limited to ±3 mm around center so that pulling the drawer stays reachable.

</details>

### 4. Place the seal with the right arm, around the guard

Env ID: `Motion_stamp_seal`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robotwin/RT-MOT-006-initial.jpg" alt="Place the seal with the right arm, around the guard · Initial scene · Main scene" width="280"><br>Initial scene · Main scene<br><br><img src="../assets/task_cards/robotwin/RT-MOT-006-final.jpg" alt="Place the seal with the right arm, around the guard · Final scene · Main scene" width="280"><br>Final scene · Main scene | **Original benchmark parent task**<br>RoboTwin's stamp_seal: pick up the seal and place it on the colored square.<br><br>**Instruct**<br>Pick up the seal with the right arm and, avoiding the fixed guard, place it on the colored square.<br><br>**Motion change**<br>Originally the arm nearer the seal could pick and place it directly; now a guard is added along the outer edge of the seal on the left. The right arm must instead reach across to pick and place it, avoiding the guard throughout.<br><br>**Success criteria**<br>The seal meets the native placement condition and, after release, is supported, within 20° of upright, and stable; the guard must not be touched at any time, and only the right arm may actually grasp the seal.<br><br>**Design rationale**<br>Tests switching the executing arm in response to a local obstacle. The guard restricts the approach space of the arm on the seal's side, so the right arm on the other side must achieve the same placement goal instead of always using the nearer arm. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Use only the right arm to pick up the seal and place it upright in the center of the colored square (within about 1 cm), without touching the fixed guard. Finish with both grippers fully open.

Shown entry: `RT-MOT-006`; seeds: `[100000, 100001]`.

[Entry and instruction config](../../platforms/robotwin/variants/instruct/motion.py) · [Environment implementation](../../platforms/robotwin/tasks/motion.py) · [Task and validation notes](../../platforms/robotwin/MOTION.md) · [Validation record](../../platforms/robotwin/tests/evidence/motion/validation.json)

Image source: simulated-robot oracle review images of the corresponding task, seed 100000.

</details>

### 5. Hold the shoe by the heel and insert it toe first under the low cover

Env ID: `Motion_place_shoe`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robotwin/RT-MOT-008-initial.jpg" alt="Hold the shoe by the heel and insert it toe first under the low cover · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robotwin/RT-MOT-008-final.jpg" alt="Hold the shoe by the heel and insert it toe first under the low cover · Final scene" width="280"><br>Final scene | **Original benchmark parent task**<br>RoboTwin's place_shoe: pick up the shoe and place it on the target mat.<br><br>**Instruct**<br>Hold the shoe by the heel, insert it toe first onto the mat under the low cover, then release it. Do not regrasp at any point.<br><br>**Motion change**<br>Originally the shoe could be picked at a usual grasp point and placed on the mat; now a low top plate and two side barriers are added above the mat. The grasp point must move to the heel, and the shoe must be inserted under the cover in one pass with the toe entering first.<br><br>**Success criteria**<br>The shoe meets the native placement condition, with target XY deviation within 3.5 × 1.8 cm, and is supported, released, and stable. All grasp contact points must be on the heel; the shoe is grasped only once, not released before insertion is complete, and the cover is never touched.<br><br>**Design rationale**<br>Tests choosing the grasp location and insertion direction based on the target space. The low cover prevents the gripper from entering along with the front of the shoe, so the heel must be held and the toe inserted first, making the grasp choice directly determine whether the rest of the motion can succeed. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Grasp the shoe by the heel, insert it toe first under the low cover onto the center of the mat without touching the cover, and release it. Complete the task without regrasping. Finish with both grippers fully open.

Shown entry: `RT-MOT-008`; seeds: `[100000, 100001]`.

[Entry and instruction config](../../platforms/robotwin/variants/instruct/motion.py) · [Environment implementation](../../platforms/robotwin/tasks/motion.py) · [Task and validation notes](../../platforms/robotwin/MOTION.md) · [Validation record](../../platforms/robotwin/tests/evidence/motion/validation.json)

Image source: simulated-robot oracle review images of the corresponding task, seed 100000.

Validation scope: single scene only, no mirror; the shoe is fixed to the official 041_shoe/base5 and starts on the right.

</details>

### 6. Lift the bowl over the low wall onto the plate

Env ID: `Motion_place_container_plate`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robotwin/RT-MOT-010-initial.jpg" alt="Lift the bowl over the low wall onto the plate · Initial scene · Main scene" width="280"><br>Initial scene · Main scene<br><br><img src="../assets/task_cards/robotwin/RT-MOT-010-final.jpg" alt="Lift the bowl over the low wall onto the plate · Final scene · Main scene" width="280"><br>Final scene · Main scene | **Original benchmark parent task**<br>RoboTwin's place_container_plate: pick up the bowl and place it on the plate.<br><br>**Instruct**<br>Lift the bowl over the low wall, then place it on the plate.<br><br>**Motion change**<br>The original task lifts the bowl about 10 cm and then moves it sideways; now a 12 cm tall wall is added in the middle. The bottom of the bowl must first be raised above the top of the wall, then the bowl is carried sideways and lowered onto the plate.<br><br>**Success criteria**<br>The native place-on-plate condition is met and the bowl is supported and stable after release; while the bowl crosses the plane of the wall, its bottom must be above the top of the wall; neither the robot nor the bowl may touch the wall at any time.<br><br>**Design rationale**<br>Tests adjusting the lift height to the obstacle height. A low wall taller than the original carrying lift is added while the bowl-plate goal is kept, so the lift must be increased before moving sideways. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Lift the bowl over the low wall and place it in the center of the plate. Do not let the grippers, arms, or bowl touch the wall at any time. Finish with both grippers fully open.

Shown entry: `RT-MOT-010`; seeds: `[100000, 100001]`.

[Entry and instruction config](../../platforms/robotwin/variants/instruct/motion.py) · [Environment implementation](../../platforms/robotwin/tasks/motion.py) · [Task and validation notes](../../platforms/robotwin/MOTION.md) · [Validation record](../../platforms/robotwin/tests/evidence/motion/validation.json)

Image source: simulated-robot oracle review images of the corresponding task, seed 100000.

Validation scope: the two entries have the same instruction and differ only in the left/right layout of the scene.

</details>

## Composition

### 1. Desk, three stages: mouse → stapler → phone

Env ID: `Composition_desk`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robotwin/RT-COMP-001-initial.jpg" alt="Desk, three stages: mouse → stapler → phone · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robotwin/RT-COMP-001-final.jpg" alt="Desk, three stages: mouse → stapler → phone · Final scene" width="280"><br>Final scene | **Original benchmark parent task**<br>From three independent parent tasks: put the mouse on the mouse pad, press the stapler, and put the phone on its stand.<br><br>**Instruct**<br>First put the mouse on the mouse pad, then press the stapler, and finally put the phone on its stand. Finish each step before starting the next.<br><br>**Success criteria**<br>The stages are completed in the order mouse → stapler → phone; touching a later stage's object before the current stage is complete counts as out of order. Placement stages require actually grasping the object, placing it on the target support surface, releasing it, and keeping it stable for 125 physics steps, and it must still be in place at the end; the stapler stage must trigger the native press-completion event.<br><br>**Design rationale**<br>Tests organizing three previously seen manipulations into a new continuous task. The mouse, stapler, and phone are placed in one scene and must be handled stage by stage, so executing only a single familiar step is not enough. |

<details>
<summary>Exact English instruction and implementation record</summary>

> First, place the mouse in the center of its pad, turned so its long side points toward the robot; then press the stapler; finally stand the phone in its stand. Complete each operation before starting the next, and do not touch the objects of a later operation early. Fully open both grippers after each operation, and leave every placed object where it is until the end.

Shown entry: `RT-COMP-001`; seeds: `[100000, 100001]`.

[Entry and instruction config](../../platforms/robotwin/variants/instruct/composition.py) · [Environment implementation](../../platforms/robotwin/tasks/composition.py) · [Task and validation notes](../../platforms/robotwin/COMPOSITION.md) · [Validation record](../../platforms/robotwin/tests/evidence/composition/validation.json)

Image source: simulated-robot oracle initial and final states for the shown instruction.

Validation scope: the stapler stage is judged by the native press event.

</details>

### 2. Tableware, three stages: cup → switch → bowl

Env ID: `Composition_tableware`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robotwin/RT-COMP-002-initial.jpg" alt="Tableware, three stages: cup → switch → bowl · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robotwin/RT-COMP-002-final.jpg" alt="Tableware, three stages: cup → switch → bowl · Final scene" width="280"><br>Final scene | **Original benchmark parent task**<br>From three independent parent tasks: put the empty cup on the coaster, press the switch to its target position, and put the bowl on the plate.<br><br>**Instruct**<br>First put the empty cup on the coaster, then press the switch to its target position, and finally put the bowl on the plate. Finish each step before starting the next.<br><br>**Success criteria**<br>The stages are completed in the order cup → switch → bowl; touching a later stage's object early counts as out of order. The cup and bowl must actually be grasped, supported by their targets, released, and stable for 125 physics steps, and still in place at the end. The switch must reach its target under finger contact and hold for 25 steps; it need not be held down afterward.<br><br>**Design rationale**<br>Tests chaining place, press, and place again in one scene. Inserting the switch step in the middle requires switching the manipulated object according to the instruction, so the task cannot be reduced to moving tableware back to back. |

<details>
<summary>Exact English instruction and implementation record</summary>

> First, place the empty cup upright in the center of its coaster; then press the switch to its target position; finally place the bowl in the center of the plate. Complete each operation before starting the next, and do not touch the objects of a later operation early. Fully open both grippers after each operation, and leave every placed object where it is until the end.

Shown entry: `RT-COMP-002`; seeds: `[100000, 100001]`.

[Entry and instruction config](../../platforms/robotwin/variants/instruct/composition.py) · [Environment implementation](../../platforms/robotwin/tasks/composition.py) · [Task and validation notes](../../platforms/robotwin/COMPOSITION.md) · [Validation record](../../platforms/robotwin/tests/evidence/composition/validation.json)

Image source: simulated-robot oracle initial and final states for the shown instruction.

Validation scope: the switch orientation is fixed at 135°, which the parent task allows.

</details>

### 3. Handover, three stages: block → bell → mouse

Env ID: `Composition_handover`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robotwin/RT-COMP-003-initial.jpg" alt="Handover, three stages: block → bell → mouse · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robotwin/RT-COMP-003-final.jpg" alt="Handover, three stages: block → bell → mouse · Final scene" width="280"><br>Final scene | **Original benchmark parent task**<br>From three independent parent tasks: the left arm hands a block to the right arm, which places it on the blue platform; press the bell; and put the mouse on the mouse pad.<br><br>**Instruct**<br>First pass the block from the left gripper to the right gripper and place it on the blue platform, then press the bell, and finally put the mouse on the mouse pad. Finish each step before starting the next.<br><br>**Success criteria**<br>The stages are completed in the order block handover and placement → bell press → mouse placement; touching a later stage early is a failure. Once the block leaves its support it must be held by the left arm, then both arms, then the right arm in sequence; dropping it on the table and picking it up again does not count as a handover. Placed objects must be supported by their targets, released, and stable for 125 steps, and still in place at the end; the bell must ring.<br><br>**Design rationale**<br>Tests combining a bimanual handover with subsequent single-step manipulations. The handover, bell press, and mouse placement are chained into one instruction, and the actual handover process is recorded so the block cannot simply be moved to the goal while skipping the handover. |

<details>
<summary>Exact English instruction and implementation record</summary>

> First, pick up the block with the left gripper, pass it to the right gripper, and stand it upright in the center of the blue platform, with the same end down as at the start; then press the bell; finally place the mouse in the center of its pad, turned so its long side points toward the robot. Complete each operation before starting the next, and do not touch the objects of a later operation early. Fully open both grippers after each operation, and leave every placed object where it is until the end.

Shown entry: `RT-COMP-003`; seeds: `[100000, 100001]`.

[Entry and instruction config](../../platforms/robotwin/variants/instruct/composition.py) · [Environment implementation](../../platforms/robotwin/tasks/composition.py) · [Task and validation notes](../../platforms/robotwin/COMPOSITION.md) · [Validation record](../../platforms/robotwin/tests/evidence/composition/validation.json)

Image source: simulated-robot oracle initial and final states for the shown instruction.

</details>

### 4. Drawer, three stages: Rubik's cube → switch → bowl

Env ID: `Composition_drawer`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robotwin/RT-COMP-004-initial.jpg" alt="Drawer, three stages: Rubik's cube → switch → bowl · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robotwin/RT-COMP-004-final.jpg" alt="Drawer, three stages: Rubik's cube → switch → bowl · Final scene" width="280"><br>Final scene | **Original benchmark parent task**<br>From three independent parent tasks: open the drawer and put an object inside, press the switch to its target position, and put the bowl on the plate.<br><br>**Instruct**<br>First open the drawer and put the Rubik's cube inside, then press the switch to its target position, and finally put the bowl on the plate. Finish each step before starting the next.<br><br>**Success criteria**<br>The stages are completed in the order drawer storage → switch → bowl placement; touching a later stage early is a failure. The Rubik's cube must be entirely inside the open drawer and supported by its floor; the cube and the bowl must actually be grasped, stable for 125 steps after release, and remain in place. The switch only needs to be pressed to its target by contact and held for 25 steps; the drawer does not need to be closed.<br><br>**Design rationale**<br>Tests continuous switching between storing, pressing, and placing. The three parent tasks share one tabletop, with the plate moved to the side of the drawer to leave working space, so the entire sequence must be understood rather than stopping after the storage step. |

<details>
<summary>Exact English instruction and implementation record</summary>

> First, open the drawer and put the Rubik's cube fully inside it; then press the switch to its target position; finally place the bowl in the center of the plate. Complete each operation before starting the next, and do not touch the objects of a later operation early. Fully open both grippers after each operation, and leave every placed object where it is until the end.

Shown entry: `RT-COMP-004`; seeds: `[100000, 100001]`.

[Entry and instruction config](../../platforms/robotwin/variants/instruct/composition.py) · [Environment implementation](../../platforms/robotwin/tasks/composition.py) · [Task and validation notes](../../platforms/robotwin/COMPOSITION.md) · [Validation record](../../platforms/robotwin/tests/evidence/composition/validation.json)

Image source: simulated-robot oracle initial and final states for the shown instruction.

Validation scope: the plate is moved to the side (x=-0.20, y=-0.17) to avoid the drawer's sweep, which is outside the parent task's original plate position range; closing the drawer is not required.

</details>
