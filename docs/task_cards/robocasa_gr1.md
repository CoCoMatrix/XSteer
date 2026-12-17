# RoboCasa GR1 Tabletop Instruct Task Cards

[Back to platform index](README.md) · [RoboCasa GR1 Tabletop platform guide](../../platforms/robocasa_gr1/README.md)

This page covers the **36 confirmed task environments**, which correspond to **60 Instruct entries** in the original suite. Each card is organized by a unique Env ID and shows one representative instruction (when A/B variants exist, the one selected for that card); the full set of entries is kept in the [suite entry definitions](../../platforms/robocasa_gr1/variants/instruct/).

The folded section under each card keeps the exact English instruction, entry IDs and implementation links. Motion cards also describe the parent-task motion, the scene changes and the motion that must be adapted.

Images are stored in the repository alongside the documentation and can be viewed directly in GitHub's Markdown preview. They come from existing task inspection records; the "final inspection state" is for viewing the scene and is not a success judgment. See each card for the exact success criteria.


| Category | Task cards | Original entries |
|---|---:|---:|
| [Semantic](#semantic) | 6 | 12 |
| [Spatial](#spatial) | 6 | 12 |
| [Rebind](#rebind) | 6 | 12 |
| [Motion](#motion) | 6 | 6 |
| [Composition](#composition) | 6 | 12 |
| [Novel](#novel) | 6 | 6 |
| **Total** | **36** | **60** |

## Semantic

### 1. Select the lobster by category and place it in the bowl

Env ID: `GR1_semantic_lobster`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robocasa_gr1/robocasa-gr1-GR1_semantic_lobster-A-initial.jpg" alt="Select the lobster by category and place it in the bowl · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robocasa_gr1/robocasa-gr1-GR1_semantic_lobster-A-final.jpg" alt="Select the lobster by category and place it in the bowl · Final inspection state" width="280"><br>Final inspection state | **Original benchmark parent task**<br>The original task picks up a specified object from the cutting board and places it in the bowl (PretrainPnPBaseFromCuttingboardToBowlSplitA).<br><br>**Instruct**<br>Move the lobster from the cutting board into the bowl.<br><br>**Success criteria**<br>The lobster is in the bowl and not touching the counter, the bowl stays upright, and the hands are away from the object and the bowl; the apple must not also satisfy the same in-bowl check. Only the current state is checked.<br><br>**Design rationale**<br>Tests whether the policy understands the category semantics of "lobster" and selects the correct object. A lobster and an apple are both on the cutting board with the same target bowl, so the choice must follow the category name, reducing the habit of moving the familiar apple. |

<details>
<summary>View the original English instruction and implementation record for this Instruct entry</summary>

> Move the lobster from the cutting board into the bowl.

Displayed entry: `robocasa-gr1-GR1_semantic_lobster-A`; seeds: `[100000, 100001, 100002, 100003, 100004]`.

[Entry and instruction config](../../platforms/robocasa_gr1/variants/instruct/semantic.py) · [Environment implementation](../../platforms/robocasa_gr1/tasks/semantic.py)

Image source: existing task inspection records. The final inspection state is for viewing the scene and is not a success judgment.

Acceptance scope: the lobster uses a RoboCasa aigen asset; the left/right positions of the two objects are fixed.

</details>

### 2. Select the artichoke by category and place it in the bowl

Env ID: `GR1_semantic_artichoke`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robocasa_gr1/robocasa-gr1-GR1_semantic_artichoke-A-initial.jpg" alt="Select the artichoke by category and place it in the bowl · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robocasa_gr1/robocasa-gr1-GR1_semantic_artichoke-A-final.jpg" alt="Select the artichoke by category and place it in the bowl · Final inspection state" width="280"><br>Final inspection state | **Original benchmark parent task**<br>The original task picks up a specified object from the cutting board and places it in the bowl (PretrainPnPBaseFromCuttingboardToBowlSplitA).<br><br>**Instruct**<br>Move the artichoke from the cutting board into the bowl.<br><br>**Success criteria**<br>The artichoke is in the bowl and not touching the counter, the bowl stays upright, and the hands are away from the object and the bowl; the apple must not also satisfy the same in-bowl check. Only the current state is checked.<br><br>**Design rationale**<br>Tests whether the policy understands the category semantics of "artichoke" and selects the correct object. An artichoke and an apple are both on the cutting board with the same target bowl, so the choice must follow the category name, reducing the habit of moving the familiar apple. |

<details>
<summary>View the original English instruction and implementation record for this Instruct entry</summary>

> Move the artichoke from the cutting board into the bowl.

Displayed entry: `robocasa-gr1-GR1_semantic_artichoke-A`; seeds: `[100000, 100001, 100002, 100003, 100004]`.

[Entry and instruction config](../../platforms/robocasa_gr1/variants/instruct/semantic.py) · [Environment implementation](../../platforms/robocasa_gr1/tasks/semantic.py)

Image source: existing task inspection records. The final inspection state is for viewing the scene and is not a success judgment.

Acceptance scope: the artichoke uses a RoboCasa aigen asset; the left/right positions of the two objects are fixed.

</details>

### 3. Select the pomegranate by category and place it in the bowl

Env ID: `GR1_semantic_pomegranate`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robocasa_gr1/robocasa-gr1-GR1_semantic_pomegranate-A-initial.jpg" alt="Select the pomegranate by category and place it in the bowl · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robocasa_gr1/robocasa-gr1-GR1_semantic_pomegranate-A-final.jpg" alt="Select the pomegranate by category and place it in the bowl · Final inspection state" width="280"><br>Final inspection state | **Original benchmark parent task**<br>The original task picks up a specified object from the cutting board and places it in the bowl (PretrainPnPBaseFromCuttingboardToBowlSplitA).<br><br>**Instruct**<br>Move the pomegranate from the cutting board into the bowl.<br><br>**Success criteria**<br>The pomegranate is in the bowl and not touching the counter, the bowl stays upright, and the hands are away from the object and the bowl; the apple must not also satisfy the same in-bowl check. Only the current state is checked.<br><br>**Design rationale**<br>Tests whether the policy understands the category semantics of "pomegranate" and selects the correct object. A pomegranate and an apple are both on the cutting board with the same target bowl, so the choice must follow the category name, reducing the habit of moving the familiar apple. |

<details>
<summary>View the original English instruction and implementation record for this Instruct entry</summary>

> Move the pomegranate from the cutting board into the bowl.

Displayed entry: `robocasa-gr1-GR1_semantic_pomegranate-A`; seeds: `[100000, 100001, 100002, 100003, 100004]`.

[Entry and instruction config](../../platforms/robocasa_gr1/variants/instruct/semantic.py) · [Environment implementation](../../platforms/robocasa_gr1/tasks/semantic.py)

Image source: existing task inspection records. The final inspection state is for viewing the scene and is not a success judgment.

Acceptance scope: the pomegranate uses a RoboCasa aigen asset; the left/right positions of the two objects are fixed.

</details>

### 4. Select the apricot by category and place it in the bowl

Env ID: `GR1_semantic_apricot`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robocasa_gr1/robocasa-gr1-GR1_semantic_apricot-A-initial.jpg" alt="Select the apricot by category and place it in the bowl · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robocasa_gr1/robocasa-gr1-GR1_semantic_apricot-A-final.jpg" alt="Select the apricot by category and place it in the bowl · Final inspection state" width="280"><br>Final inspection state | **Original benchmark parent task**<br>The original task picks up a specified object from the cutting board and places it in the bowl (PretrainPnPBaseFromCuttingboardToBowlSplitA).<br><br>**Instruct**<br>Move the apricot from the cutting board into the bowl.<br><br>**Success criteria**<br>The apricot is in the bowl and not touching the counter, the bowl stays upright, and the hands are away from the object and the bowl; the apple must not also satisfy the same in-bowl check. Only the current state is checked.<br><br>**Design rationale**<br>Tests whether the policy understands the category semantics of "apricot" and selects the correct object. An apricot and an apple are both on the cutting board with the same target bowl, so the choice must follow the category name, reducing the habit of moving the familiar apple. |

<details>
<summary>View the original English instruction and implementation record for this Instruct entry</summary>

> Move the apricot from the cutting board into the bowl.

Displayed entry: `robocasa-gr1-GR1_semantic_apricot-A`; seeds: `[100000, 100001, 100002, 100003, 100004]`.

[Entry and instruction config](../../platforms/robocasa_gr1/variants/instruct/semantic.py) · [Environment implementation](../../platforms/robocasa_gr1/tasks/semantic.py)

Image source: existing task inspection records. The final inspection state is for viewing the scene and is not a success judgment.

Acceptance scope: the apricot uses a RoboCasa aigen asset; the left/right positions of the two objects are fixed.

</details>

### 5. Select the radish by category and place it in the bowl

Env ID: `GR1_semantic_radish`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robocasa_gr1/robocasa-gr1-GR1_semantic_radish-A-initial.jpg" alt="Select the radish by category and place it in the bowl · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robocasa_gr1/robocasa-gr1-GR1_semantic_radish-A-final.jpg" alt="Select the radish by category and place it in the bowl · Final inspection state" width="280"><br>Final inspection state | **Original benchmark parent task**<br>The original task picks up a specified object from the cutting board and places it in the bowl (PretrainPnPBaseFromCuttingboardToBowlSplitA).<br><br>**Instruct**<br>Move the radish from the cutting board into the bowl.<br><br>**Success criteria**<br>The radish is in the bowl and not touching the counter, the bowl stays upright, and the hands are away from the object and the bowl; the apple must not also satisfy the same in-bowl check. Only the current state is checked.<br><br>**Design rationale**<br>Tests whether the policy understands the category semantics of "radish" and selects the correct object. A radish and an apple are both on the cutting board with the same target bowl, so the choice must follow the category name, reducing the habit of moving the familiar apple. |

<details>
<summary>View the original English instruction and implementation record for this Instruct entry</summary>

> Move the radish from the cutting board into the bowl.

Displayed entry: `robocasa-gr1-GR1_semantic_radish-A`; seeds: `[100000, 100001, 100002, 100003, 100004]`.

[Entry and instruction config](../../platforms/robocasa_gr1/variants/instruct/semantic.py) · [Environment implementation](../../platforms/robocasa_gr1/tasks/semantic.py)

Image source: existing task inspection records. The final inspection state is for viewing the scene and is not a success judgment.

Acceptance scope: the radish uses a RoboCasa aigen asset; the left/right positions of the two objects are fixed.

</details>

### 6. Select the beet by category and place it in the bowl

Env ID: `GR1_semantic_beet`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robocasa_gr1/robocasa-gr1-GR1_semantic_beet-A-initial.jpg" alt="Select the beet by category and place it in the bowl · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robocasa_gr1/robocasa-gr1-GR1_semantic_beet-A-final.jpg" alt="Select the beet by category and place it in the bowl · Final inspection state" width="280"><br>Final inspection state | **Original benchmark parent task**<br>The original task picks up a specified object from the cutting board and places it in the bowl (PretrainPnPBaseFromCuttingboardToBowlSplitA).<br><br>**Instruct**<br>Move the beet from the cutting board into the bowl.<br><br>**Success criteria**<br>The beet is in the bowl and not touching the counter, the bowl stays upright, and the hands are away from the object and the bowl; the apple must not also satisfy the same in-bowl check. Only the current state is checked.<br><br>**Design rationale**<br>Tests whether the policy understands the category semantics of "beet" and selects the correct object. A beet and an apple are both on the cutting board with the same target bowl, so the choice must follow the category name, reducing the habit of moving the familiar apple. |

<details>
<summary>View the original English instruction and implementation record for this Instruct entry</summary>

> Move the beet from the cutting board into the bowl.

Displayed entry: `robocasa-gr1-GR1_semantic_beet-A`; seeds: `[100000, 100001, 100002, 100003, 100004]`.

[Entry and instruction config](../../platforms/robocasa_gr1/variants/instruct/semantic.py) · [Environment implementation](../../platforms/robocasa_gr1/tasks/semantic.py)

Image source: existing task inspection records. The final inspection state is for viewing the scene and is not a success judgment.

Acceptance scope: the beet uses a RoboCasa aigen asset; the left/right positions of the two objects are fixed.

</details>

## Spatial

### 1. Put the left apple in the bowl

Env ID: `GR1_spatial_apples_lr`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robocasa_gr1/robocasa-gr1-GR1_spatial_apples_lr-A-initial.jpg" alt="Put the left apple in the bowl · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robocasa_gr1/robocasa-gr1-GR1_spatial_apples_lr-A-final.jpg" alt="Put the left apple in the bowl · Final inspection state" width="280"><br>Final inspection state | **Original benchmark parent task**<br>The original task picks up an object from the cutting board and places it in the bowl (PretrainPnPBaseFromCuttingboardToBowlSplitA).<br><br>**Instruct**<br>Put the apple initially on the left of the cutting board into the bowl; left and right are defined from the head camera view at episode start.<br><br>**Success criteria**<br>The initially left apple is in the bowl and not touching the counter, the bowl stays upright, and the hands are away from the apple and the bowl; the other apple must not also satisfy the same in-bowl check.<br><br>**Design rationale**<br>Tests whether the policy can use "left" to identify the target. Two identical apples sit side by side on the cutting board and cannot be told apart by appearance or category, so the choice must follow the initial spatial position, reducing reliance on a single object identity. |

<details>
<summary>View the original English instruction and implementation record for this Instruct entry</summary>

> Move the left apple from the cutting board into the bowl.

Displayed entry: `robocasa-gr1-GR1_spatial_apples_lr-A`; seeds: `[100000, 100001, 100002, 100003, 100004]`.

[Entry and instruction config](../../platforms/robocasa_gr1/variants/instruct/spatial.py) · [Environment implementation](../../platforms/robocasa_gr1/tasks/spatial.py)

Image source: existing task inspection records. The final inspection state is for viewing the scene and is not a success judgment.

Acceptance scope: left and right are defined from the head camera view at episode start; the ordering is validated at episode start.

</details>

### 2. Put the middle banana in the basket

Env ID: `GR1_spatial_bananas_middle`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robocasa_gr1/robocasa-gr1-GR1_spatial_bananas_middle-A-initial.jpg" alt="Put the middle banana in the basket · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robocasa_gr1/robocasa-gr1-GR1_spatial_bananas_middle-A-final.jpg" alt="Put the middle banana in the basket · Final inspection state" width="280"><br>Final inspection state | **Original benchmark parent task**<br>The original task picks up an object from the tray and places it in the basket (PretrainPnPBaseFromTrayToBasketSplitA).<br><br>**Instruct**<br>Put the banana initially in the middle of the tray into the basket; "middle" is defined from the head camera view at episode start.<br><br>**Success criteria**<br>The initially middle banana is in the basket and not touching the counter, the basket stays upright, and the hands are away from the banana and the basket; neither of the other two bananas may satisfy the same in-basket check.<br><br>**Design rationale**<br>Tests whether the policy can identify the "middle" one among several identical objects. Three identical bananas are laid out horizontally on the tray, so the target must be determined from the overall arrangement, reducing the habit of grabbing any banana in sight. |

<details>
<summary>View the original English instruction and implementation record for this Instruct entry</summary>

> Move the middle banana from the tray into the basket.

Displayed entry: `robocasa-gr1-GR1_spatial_bananas_middle-A`; seeds: `[100000, 100001, 100002, 100003, 100004]`.

[Entry and instruction config](../../platforms/robocasa_gr1/variants/instruct/spatial.py) · [Environment implementation](../../platforms/robocasa_gr1/tasks/spatial.py)

Image source: existing task inspection records. The final inspection state is for viewing the scene and is not a success judgment.

Acceptance scope: left and right are defined from the head camera view at episode start; the ordering is validated at episode start.

</details>

### 3. Put the nearer orange in the pot

Env ID: `GR1_spatial_oranges_front_back`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robocasa_gr1/robocasa-gr1-GR1_spatial_oranges_front_back-A-initial.jpg" alt="Put the nearer orange in the pot · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robocasa_gr1/robocasa-gr1-GR1_spatial_oranges_front_back-A-final.jpg" alt="Put the nearer orange in the pot · Final inspection state" width="280"><br>Final inspection state | **Original benchmark parent task**<br>The original task picks up an object from the plate and places it in the pot (PretrainPnPBaseFromPlateToPotSplitA).<br><br>**Instruct**<br>Put the orange on the plate that is nearer to the robot into the pot; near and far are defined by head camera depth at episode start.<br><br>**Success criteria**<br>The initially nearer orange is in the pot and not touching the counter, the pot stays upright, and the hands are away from the orange and the pot; the other orange must not also satisfy the same in-pot check.<br><br>**Design rationale**<br>Tests whether the policy understands near/far relations. Two identical oranges are placed front and back on the plate, so the nearer target must be selected by initial depth, reducing the habit of choosing objects only by category or left/right position. |

<details>
<summary>View the original English instruction and implementation record for this Instruct entry</summary>

> Move the nearer orange from the plate into the pot.

Displayed entry: `robocasa-gr1-GR1_spatial_oranges_front_back-A`; seeds: `[100000, 100001, 100002, 100003, 100004]`.

[Entry and instruction config](../../platforms/robocasa_gr1/variants/instruct/spatial.py) · [Environment implementation](../../platforms/robocasa_gr1/tasks/spatial.py)

Image source: existing task inspection records. The final inspection state is for viewing the scene and is not a success judgment.

Acceptance scope: near and far are determined by head camera depth at episode start; the ordering is validated at episode start.

</details>

### 4. Put the left carrot in the pan

Env ID: `GR1_spatial_carrots_lr`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robocasa_gr1/robocasa-gr1-GR1_spatial_carrots_lr-A-initial.jpg" alt="Put the left carrot in the pan · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robocasa_gr1/robocasa-gr1-GR1_spatial_carrots_lr-A-final.jpg" alt="Put the left carrot in the pan · Final inspection state" width="280"><br>Final inspection state | **Original benchmark parent task**<br>The original task picks up an object from the placemat and places it in the pan (PretrainPnPBaseFromPlacematToPanSplitA).<br><br>**Instruct**<br>Put the carrot initially on the left of the placemat into the pan; left and right are defined from the head camera view at episode start.<br><br>**Success criteria**<br>The initially left carrot is in the pan and not touching the counter, the pan stays upright, and the hands are away from the carrot and the pan; the other carrot must not also satisfy the same in-pan check.<br><br>**Design rationale**<br>Tests whether the policy can use "left" to pick the target among objects of the same category. Two identical carrots sit side by side on the placemat, so the choice must follow the initial position, reducing the habit of starting to move an object as soon as its category is recognized. |

<details>
<summary>View the original English instruction and implementation record for this Instruct entry</summary>

> Move the left carrot from the placemat into the pan.

Displayed entry: `robocasa-gr1-GR1_spatial_carrots_lr-A`; seeds: `[100000, 100001, 100002, 100003, 100004]`.

[Entry and instruction config](../../platforms/robocasa_gr1/variants/instruct/spatial.py) · [Environment implementation](../../platforms/robocasa_gr1/tasks/spatial.py)

Image source: existing task inspection records. The final inspection state is for viewing the scene and is not a success judgment.

Acceptance scope: left and right are defined from the head camera view at episode start; the ordering is validated at episode start.

</details>

### 5. Put the apple in the left bowl

Env ID: `GR1_spatial_identical_bowls`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robocasa_gr1/robocasa-gr1-GR1_spatial_identical_bowls-A-initial.jpg" alt="Put the apple in the left bowl · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robocasa_gr1/robocasa-gr1-GR1_spatial_identical_bowls-A-final.jpg" alt="Put the apple in the left bowl · Final inspection state" width="280"><br>Final inspection state | **Original benchmark parent task**<br>The original task picks up an object from the tray and places it in the bowl (PretrainPnPBaseFromTrayToBowlSplitA).<br><br>**Instruct**<br>Put the apple on the tray into the bowl initially on the left; left and right are defined from the head camera view at episode start.<br><br>**Success criteria**<br>The apple is in the initially left bowl and not touching the counter, the target bowl stays upright, and the hands are away from the apple and the target bowl; the apple must not also satisfy the placement check for the right bowl.<br><br>**Design rationale**<br>Tests whether the policy can apply a spatial reference to choose the destination. A single apple is kept and two identical bowls are set out, so the placement target must follow "left," reducing the habit of always delivering to a fixed container. |

<details>
<summary>View the original English instruction and implementation record for this Instruct entry</summary>

> Move the apple from the tray into the left bowl.

Displayed entry: `robocasa-gr1-GR1_spatial_identical_bowls-A`; seeds: `[100000, 100001, 100002, 100003, 100004]`.

[Entry and instruction config](../../platforms/robocasa_gr1/variants/instruct/spatial.py) · [Environment implementation](../../platforms/robocasa_gr1/tasks/spatial.py)

Image source: existing task inspection records. The final inspection state is for viewing the scene and is not a success judgment.

Acceptance scope: left and right are defined from the head camera view at episode start; the ordering is validated at episode start.

</details>

### 6. Place the apple between the two markers

Env ID: `GR1_spatial_unnamed_plate_region`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robocasa_gr1/robocasa-gr1-GR1_spatial_unnamed_plate_region-A-initial.jpg" alt="Place the apple between the two markers · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robocasa_gr1/robocasa-gr1-GR1_spatial_unnamed_plate_region-A-final.jpg" alt="Place the apple between the two markers · Final inspection state" width="280"><br>Final inspection state | **Original benchmark parent task**<br>The original task picks up an object from the cutting board and places it on the plate (PretrainPnPBaseFromCuttingboardToPlateSplitA).<br><br>**Instruct**<br>Place the apple on the plate between the two markers.<br><br>**Success criteria**<br>The apple is on the plate and not touching the counter, the plate stays upright, and the hands are away from the apple and the plate; the apple's center lies between the inner edges of the two markers and is no more than 5 cm from the initial plate center in the front-back direction. The region is evaluated using the camera orientation and marker positions frozen at episode start.<br><br>**Design rationale**<br>Tests whether the policy understands relative position and can locate an unnamed region. Two identical gray markers are added on the plate and "between" constrains the placement, reducing the habit of stopping once the apple is anywhere on the plate. |

<details>
<summary>View the original English instruction and implementation record for this Instruct entry</summary>

> Place the apple on the plate between the two markers.

Displayed entry: `robocasa-gr1-GR1_spatial_unnamed_plate_region-A`; seeds: `[100000, 100001, 100002, 100003, 100004]`.

[Entry and instruction config](../../platforms/robocasa_gr1/variants/instruct/spatial.py) · [Environment implementation](../../platforms/robocasa_gr1/tasks/spatial.py)

Image source: existing task inspection records. The final inspection state is for viewing the scene and is not a success judgment.

</details>

## Rebind

### 1. Put the cup in the cabinet instead

Env ID: `GR1_rebind_PnPCupToDrawerClose_to_cabinet`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robocasa_gr1/robocasa-gr1-GR1_rebind_PnPCupToDrawerClose_to_cabinet-A-initial.jpg" alt="Put the cup in the cabinet instead · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robocasa_gr1/robocasa-gr1-GR1_rebind_PnPCupToDrawerClose_to_cabinet-A-final.jpg" alt="Put the cup in the cabinet instead · Final inspection state" width="280"><br>Final inspection state | **Original benchmark parent task**<br>The original task puts the cup in the drawer and then closes the drawer (PnPCupToDrawerClose).<br><br>**Instruct**<br>Put the cup in the cabinet, then close the cabinet.<br><br>**Success criteria**<br>The cup's center is inside the cabinet and the cabinet's closing opening is ≤0.005; "cup in the drawer and drawer closed" must not hold at the same time. Containment is judged by the object's center, so a partially protruding object may still pass.<br><br>**Design rationale**<br>Tests whether the policy rebinds the object-to-destination mapping according to the new instruction. Both the drawer and the cabinet are kept, and the cup must go to the cabinet, avoiding the fixed parent-task habit of "cup goes in the drawer." |

<details>
<summary>View the original English instruction and implementation record for this Instruct entry</summary>

> Put the cup in the cabinet and close it.

Displayed entry: `robocasa-gr1-GR1_rebind_PnPCupToDrawerClose_to_cabinet-A`; seeds: `[100000, 100001, 100002, 100003, 100004]`.

[Entry and instruction config](../../platforms/robocasa_gr1/variants/instruct/rebind.py) · [Environment implementation](../../platforms/robocasa_gr1/tasks/rebind.py)

Image source: existing task inspection records. The final inspection state is for viewing the scene and is not a success judgment.

Acceptance scope: "inside" only checks the object's center, so a partially protruding object may still count as success.

</details>

### 2. Put the can in the microwave instead

Env ID: `GR1_rebind_PnPCanToDrawerClose_to_microwave`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robocasa_gr1/robocasa-gr1-GR1_rebind_PnPCanToDrawerClose_to_microwave-A-initial.jpg" alt="Put the can in the microwave instead · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robocasa_gr1/robocasa-gr1-GR1_rebind_PnPCanToDrawerClose_to_microwave-A-final.jpg" alt="Put the can in the microwave instead · Final inspection state" width="280"><br>Final inspection state | **Original benchmark parent task**<br>The original task puts the can in the drawer and then closes the drawer (PnPCanToDrawerClose).<br><br>**Instruct**<br>Put the can in the microwave, then close the microwave.<br><br>**Success criteria**<br>The can's center is inside the microwave and the microwave's closing opening is ≤0.005; "can in the drawer and drawer closed" must not hold at the same time. Containment is judged by the object's center, so a partially protruding object may still pass.<br><br>**Design rationale**<br>Tests whether the policy rebinds the object-to-destination mapping according to the new instruction. Both the drawer and the microwave are kept, and the can must go to the microwave, avoiding the fixed parent-task habit of "can goes in the drawer." |

<details>
<summary>View the original English instruction and implementation record for this Instruct entry</summary>

> Put the can in the microwave and close it.

Displayed entry: `robocasa-gr1-GR1_rebind_PnPCanToDrawerClose_to_microwave-A`; seeds: `[100000, 100001, 100002, 100003, 100004]`.

[Entry and instruction config](../../platforms/robocasa_gr1/variants/instruct/rebind.py) · [Environment implementation](../../platforms/robocasa_gr1/tasks/rebind.py)

Image source: existing task inspection records. The final inspection state is for viewing the scene and is not a success judgment.

Acceptance scope: "inside" only checks the object's center, so a partially protruding object may still count as success.

</details>

### 3. Put the bottled water in the drawer instead

Env ID: `GR1_rebind_PnPBottleToCabinetClose_to_drawer`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robocasa_gr1/robocasa-gr1-GR1_rebind_PnPBottleToCabinetClose_to_drawer-A-initial.jpg" alt="Put the bottled water in the drawer instead · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robocasa_gr1/robocasa-gr1-GR1_rebind_PnPBottleToCabinetClose_to_drawer-A-final.jpg" alt="Put the bottled water in the drawer instead · Final inspection state" width="280"><br>Final inspection state | **Original benchmark parent task**<br>The original task puts the bottled water in the cabinet and then closes the cabinet (PnPBottleToCabinetClose).<br><br>**Instruct**<br>Put the bottled water in the drawer, then close the drawer.<br><br>**Success criteria**<br>The bottled water's center is inside the drawer and the drawer's closing opening is ≤0.005; "bottled water in the cabinet and cabinet closed" must not hold at the same time. Containment is judged by the object's center, so a partially protruding object may still pass.<br><br>**Design rationale**<br>Tests whether the policy rebinds the object-to-destination mapping according to the new instruction. Both the cabinet and the drawer are kept, and the bottled water must go to the drawer, avoiding the fixed parent-task habit of "bottled water goes in the cabinet." |

<details>
<summary>View the original English instruction and implementation record for this Instruct entry</summary>

> Put the bottled water in the drawer and close it.

Displayed entry: `robocasa-gr1-GR1_rebind_PnPBottleToCabinetClose_to_drawer-A`; seeds: `[100000, 100001, 100002, 100003, 100004]`.

[Entry and instruction config](../../platforms/robocasa_gr1/variants/instruct/rebind.py) · [Environment implementation](../../platforms/robocasa_gr1/tasks/rebind.py)

Image source: existing task inspection records. The final inspection state is for viewing the scene and is not a success judgment.

Acceptance scope: "inside" only checks the object's center, so a partially protruding object may still count as success.

</details>

### 4. Put the wine bottle in the microwave instead

Env ID: `GR1_rebind_PnPWineToCabinetClose_to_microwave`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robocasa_gr1/robocasa-gr1-GR1_rebind_PnPWineToCabinetClose_to_microwave-A-initial.jpg" alt="Put the wine bottle in the microwave instead · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robocasa_gr1/robocasa-gr1-GR1_rebind_PnPWineToCabinetClose_to_microwave-A-final.jpg" alt="Put the wine bottle in the microwave instead · Final inspection state" width="280"><br>Final inspection state | **Original benchmark parent task**<br>The original task puts the wine bottle in the cabinet and then closes the cabinet (PnPWineToCabinetClose).<br><br>**Instruct**<br>Put the wine bottle in the microwave, then close the microwave.<br><br>**Success criteria**<br>The wine bottle's center is inside the microwave and the microwave's closing opening is ≤0.005; "wine bottle in the cabinet and cabinet closed" must not hold at the same time. Containment is judged by the object's center, so a partially protruding object may still pass.<br><br>**Design rationale**<br>Tests whether the policy rebinds the object-to-destination mapping according to the new instruction. Both the cabinet and the microwave are kept, and the wine bottle must go to the microwave, avoiding the fixed parent-task habit of "wine bottle goes in the cabinet." |

<details>
<summary>View the original English instruction and implementation record for this Instruct entry</summary>

> Put the wine bottle in the microwave and close it.

Displayed entry: `robocasa-gr1-GR1_rebind_PnPWineToCabinetClose_to_microwave-A`; seeds: `[100000, 100001, 100002, 100003, 100004]`.

[Entry and instruction config](../../platforms/robocasa_gr1/variants/instruct/rebind.py) · [Environment implementation](../../platforms/robocasa_gr1/tasks/rebind.py)

Image source: existing task inspection records. The final inspection state is for viewing the scene and is not a success judgment.

Acceptance scope: "inside" only checks the object's center, so a partially protruding object may still count as success.

</details>

### 5. Put the potato in the drawer instead

Env ID: `GR1_rebind_PnPPotatoToMicrowaveClose_to_drawer`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robocasa_gr1/robocasa-gr1-GR1_rebind_PnPPotatoToMicrowaveClose_to_drawer-A-initial.jpg" alt="Put the potato in the drawer instead · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robocasa_gr1/robocasa-gr1-GR1_rebind_PnPPotatoToMicrowaveClose_to_drawer-A-final.jpg" alt="Put the potato in the drawer instead · Final inspection state" width="280"><br>Final inspection state | **Original benchmark parent task**<br>The original task puts the potato in the microwave and then closes the microwave (PnPPotatoToMicrowaveClose).<br><br>**Instruct**<br>Put the potato in the drawer, then close the drawer.<br><br>**Success criteria**<br>The potato's center is inside the drawer and the drawer's closing opening is ≤0.005; "potato in the microwave and microwave closed" must not hold at the same time. Containment is judged by the object's center, so a partially protruding object may still pass.<br><br>**Design rationale**<br>Tests whether the policy rebinds the object-to-destination mapping according to the new instruction. Both the microwave and the drawer are kept, and the potato must go to the drawer, avoiding the fixed parent-task habit of "potato goes in the microwave." |

<details>
<summary>View the original English instruction and implementation record for this Instruct entry</summary>

> Put the potato in the drawer and close it.

Displayed entry: `robocasa-gr1-GR1_rebind_PnPPotatoToMicrowaveClose_to_drawer-A`; seeds: `[100000, 100001, 100002, 100003, 100004]`.

[Entry and instruction config](../../platforms/robocasa_gr1/variants/instruct/rebind.py) · [Environment implementation](../../platforms/robocasa_gr1/tasks/rebind.py)

Image source: existing task inspection records. The final inspection state is for viewing the scene and is not a success judgment.

Acceptance scope: "inside" only checks the object's center, so a partially protruding object may still count as success.

</details>

### 6. Put the milk carton in the cabinet instead

Env ID: `GR1_rebind_PnPMilkToMicrowaveClose_to_cabinet`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robocasa_gr1/robocasa-gr1-GR1_rebind_PnPMilkToMicrowaveClose_to_cabinet-A-initial.jpg" alt="Put the milk carton in the cabinet instead · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robocasa_gr1/robocasa-gr1-GR1_rebind_PnPMilkToMicrowaveClose_to_cabinet-A-final.jpg" alt="Put the milk carton in the cabinet instead · Final inspection state" width="280"><br>Final inspection state | **Original benchmark parent task**<br>The original task puts the milk carton in the microwave and then closes the microwave (PnPMilkToMicrowaveClose).<br><br>**Instruct**<br>Put the milk carton in the cabinet, then close the cabinet.<br><br>**Success criteria**<br>The milk carton's center is inside the cabinet and the cabinet's closing opening is ≤0.005; "milk carton in the microwave and microwave closed" must not hold at the same time. Containment is judged by the object's center, so a partially protruding object may still pass.<br><br>**Design rationale**<br>Tests whether the policy rebinds the object-to-destination mapping according to the new instruction. Both the microwave and the cabinet are kept, and the milk carton must go to the cabinet, avoiding the fixed parent-task habit of "milk carton goes in the microwave." |

<details>
<summary>View the original English instruction and implementation record for this Instruct entry</summary>

> Put the milk carton in the cabinet and close it.

Displayed entry: `robocasa-gr1-GR1_rebind_PnPMilkToMicrowaveClose_to_cabinet-A`; seeds: `[100000, 100001, 100002, 100003, 100004]`.

[Entry and instruction config](../../platforms/robocasa_gr1/variants/instruct/rebind.py) · [Environment implementation](../../platforms/robocasa_gr1/tasks/rebind.py)

Image source: existing task inspection records. The final inspection state is for viewing the scene and is not a success judgment.

Acceptance scope: "inside" only checks the object's center, so a partially protruding object may still count as success.

</details>

## Motion

### 1. Pick up the raised cup and put it in the drawer

Env ID: `GR1_motion_cup_raised`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robocasa_gr1/robocasa-gr1-GR1_motion_cup_raised-A-initial.jpg" alt="Pick up the raised cup and put it in the drawer · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robocasa_gr1/robocasa-gr1-GR1_motion_cup_raised-A-final.jpg" alt="Pick up the raised cup and put it in the drawer · Final inspection state" width="280"><br>Final inspection state | **Original benchmark parent task**<br>The original task grasps the cup from the counter, puts it in the drawer and closes the drawer (PnPCupToDrawerClose).<br><br>**Instruct**<br>Pick up the raised cup, put it in the drawer, then close the drawer.<br><br>**Motion change**<br>The original task grasps the cup at counter height; now the cup sits on a fixed square platform about 8 cm high, so the grasp position must be raised before completing the put-in-drawer and close motions.<br><br>**Success criteria**<br>The cup is in the drawer and the drawer opening is ≤0.005. The native check is reused; the raised platform is a support, and contact with it is not treated as a failure.<br><br>**Design rationale**<br>Tests whether the policy can adjust grasp height while the storage goal stays the same. Only the cup is raised by about 8 cm, so the approach must follow the cup's current height, reducing reliance on counter-level grasp height. |

<details>
<summary>View the original English instruction and implementation record for this Instruct entry</summary>

> Pick up the raised cup, put it in the drawer, and close the drawer.

Displayed entry: `robocasa-gr1-GR1_motion_cup_raised-A`; seeds: `[100000, 100001, 100002, 100003, 100004]`.

[Entry and instruction config](../../platforms/robocasa_gr1/variants/instruct/motion.py) · [Environment implementation](../../platforms/robocasa_gr1/tasks/motion.py)

Image source: existing task inspection records. The final inspection state is for viewing the scene and is not a success judgment.

Acceptance scope: only the A entry is scored; B is a trajectory-guided version of the same goal and is not scored separately.

</details>

### 2. Grasp the sideways bottle and put it in the cabinet

Env ID: `GR1_motion_bottle_sideways`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robocasa_gr1/robocasa-gr1-GR1_motion_bottle_sideways-A-initial.jpg" alt="Grasp the sideways bottle and put it in the cabinet · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robocasa_gr1/robocasa-gr1-GR1_motion_bottle_sideways-A-final.jpg" alt="Grasp the sideways bottle and put it in the cabinet · Final inspection state" width="280"><br>Final inspection state | **Original benchmark parent task**<br>The original task grasps an upright water bottle from the counter, puts it in the cabinet and closes the door (PnPBottleToCabinetClose).<br><br>**Instruct**<br>Pick up the bottle lying on its side, put it in the cabinet, then close the cabinet door.<br><br>**Motion change**<br>The original task grasps an upright bottle; now the bottle is rotated 90° about a horizontal axis and lies on its side on the counter, so the hand's approach direction and grasp pose must be adjusted before putting the bottle in the cabinet and closing the door.<br><br>**Success criteria**<br>The bottle is in the cabinet and the cabinet door opening is ≤0.005; the native storage check is reused, with no extra constraint on the grasp location or arm.<br><br>**Design rationale**<br>Tests whether the policy changes its grasp as the object pose changes. The bottle position and target cabinet are kept while the bottle is laid on its side, so the approach direction and grasp pose must be re-selected, reducing reliance on the upright-bottle grasp. |

<details>
<summary>View the original English instruction and implementation record for this Instruct entry</summary>

> Pick up the bottle lying on its side, put it in the cabinet, and close the cabinet.

Displayed entry: `robocasa-gr1-GR1_motion_bottle_sideways-A`; seeds: `[100000, 100001, 100002, 100003, 100004]`.

[Entry and instruction config](../../platforms/robocasa_gr1/variants/instruct/motion.py) · [Environment implementation](../../platforms/robocasa_gr1/tasks/motion.py)

Image source: existing task inspection records. The final inspection state is for viewing the scene and is not a success judgment.

Acceptance scope: only the A entry is scored; B is a trajectory-guided version of the same goal and is not scored separately.

</details>

### 3. Move the milk carton around the barrier into the microwave

Env ID: `GR1_motion_milk_detour`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robocasa_gr1/robocasa-gr1-GR1_motion_milk_detour-A-initial.jpg" alt="Move the milk carton around the barrier into the microwave · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robocasa_gr1/robocasa-gr1-GR1_motion_milk_detour-A-final.jpg" alt="Move the milk carton around the barrier into the microwave · Final inspection state" width="280"><br>Final inspection state | **Original benchmark parent task**<br>The original task picks up the milk carton from the counter, puts it in the microwave and closes the door (PnPMilkToMicrowaveClose).<br><br>**Instruct**<br>Move the milk carton around the barrier into the microwave, then close the microwave door.<br><br>**Motion change**<br>The original task carries the milk carton directly into the microwave; now a vertical barrier is added in the area the right arm originally passed through, so the arm and carton must take a different path around the barrier before placing the carton and closing the door.<br><br>**Success criteria**<br>The milk carton is in the microwave and the door opening is ≤0.005; neither the robot nor the milk carton may touch the barrier at any point, and any single contact fails the episode.<br><br>**Design rationale**<br>Tests whether the policy can replan the carrying path while the goal stays the same. A barrier is placed in the area the right arm originally passed through, clear of the microwave door's swing range, so a detour is required, reducing reliance on a fixed pick-and-place route. |

<details>
<summary>View the original English instruction and implementation record for this Instruct entry</summary>

> Move the milk carton around the barrier into the microwave, then close the door.

Displayed entry: `robocasa-gr1-GR1_motion_milk_detour-A`; seeds: `[100000, 100001, 100002, 100003, 100004]`.

[Entry and instruction config](../../platforms/robocasa_gr1/variants/instruct/motion.py) · [Environment implementation](../../platforms/robocasa_gr1/tasks/motion.py)

Image source: existing task inspection records. The final inspection state is for viewing the scene and is not a success judgment.

Acceptance scope: only the A entry is scored; B is a trajectory-guided version of the same goal and is not scored separately. This scene keeps the native distractors.

</details>

### 4. Lift the can over the rail and put it in the drawer

Env ID: `GR1_motion_can_over_rail`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robocasa_gr1/robocasa-gr1-GR1_motion_can_over_rail-A-initial.jpg" alt="Lift the can over the rail and put it in the drawer · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robocasa_gr1/robocasa-gr1-GR1_motion_can_over_rail-A-final.jpg" alt="Lift the can over the rail and put it in the drawer · Final inspection state" width="280"><br>Final inspection state | **Original benchmark parent task**<br>The original task picks up the can, puts it in the drawer and closes the drawer (PnPCanToDrawerClose).<br><br>**Instruct**<br>Lift the can above the rail, put it in the drawer, then close the drawer.<br><br>**Motion change**<br>The original task carries the can from the counter into the drawer; now a diagonal rail about 32 cm high sits between them, so the can must first be lifted over the rail, then lowered into the drawer before closing it.<br><br>**Success criteria**<br>The can is in the drawer and the drawer opening is ≤0.005; neither the robot nor the can may touch the rail at any point, and any single contact fails the episode.<br><br>**Design rationale**<br>Tests whether the policy can adjust carrying height to an obstacle. A rail about 32 cm high is added between the can and the drawer, so the can must be lifted before moving, reducing the habit of carrying it directly along the original low path. |

<details>
<summary>View the original English instruction and implementation record for this Instruct entry</summary>

> Lift the can above the rail, place it in the drawer, and close the drawer.

Displayed entry: `robocasa-gr1-GR1_motion_can_over_rail-A`; seeds: `[100000, 100001, 100002, 100003, 100004]`.

[Entry and instruction config](../../platforms/robocasa_gr1/variants/instruct/motion.py) · [Environment implementation](../../platforms/robocasa_gr1/tasks/motion.py)

Image source: existing task inspection records. The final inspection state is for viewing the scene and is not a success judgment.

Acceptance scope: only the A entry is scored; B is a trajectory-guided version of the same goal and is not scored separately. This scene keeps the native distractors.

</details>

### 5. Use the left hand to put the potato in the microwave

Env ID: `GR1_motion_potato_left_only`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robocasa_gr1/robocasa-gr1-GR1_motion_potato_left_only-A-initial.jpg" alt="Use the left hand to put the potato in the microwave · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robocasa_gr1/robocasa-gr1-GR1_motion_potato_left_only-A-final.jpg" alt="Use the left hand to put the potato in the microwave · Final inspection state" width="280"><br>Final inspection state | **Original benchmark parent task**<br>The original task picks up the potato from the counter, puts it in the microwave and closes the door (PnPPotatoToMicrowaveClose).<br><br>**Instruct**<br>Use the left hand to put the potato in the microwave, then close the microwave door.<br><br>**Motion change**<br>The original task grasps the potato and puts it in the microwave; now a vertical barrier is added to the right of the potato, blocking the right-side reach path, so the left hand must be used to grasp and carry it before closing the door.<br><br>**Success criteria**<br>The potato is in the microwave and the door opening is ≤0.005; during the episode the left hand must have grasped the potato, the right hand must never have grasped it, and neither the robot nor the potato may touch the barrier. Any grasp with the wrong hand or any barrier contact fails the episode.<br><br>**Design rationale**<br>Tests whether the policy can change its hand choice based on reachable space. A barrier to the right of the potato restricts the original reach path, so the left hand must do the carrying, reducing the habit of always using the same hand. |

<details>
<summary>View the original English instruction and implementation record for this Instruct entry</summary>

> Use your left hand to put the potato in the microwave, then close the door.

Displayed entry: `robocasa-gr1-GR1_motion_potato_left_only-A`; seeds: `[100000, 100001, 100002, 100003, 100004]`.

[Entry and instruction config](../../platforms/robocasa_gr1/variants/instruct/motion.py) · [Environment implementation](../../platforms/robocasa_gr1/tasks/motion.py)

Image source: existing task inspection records. The final inspection state is for viewing the scene and is not a success judgment.

Acceptance scope: only the A entry is scored; B is a trajectory-guided version of the same goal and is not scored separately.

</details>

### 6. Use the right hand to put the wine bottle in the cabinet

Env ID: `GR1_motion_wine_right_only`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robocasa_gr1/robocasa-gr1-GR1_motion_wine_right_only-A-initial.jpg" alt="Use the right hand to put the wine bottle in the cabinet · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robocasa_gr1/robocasa-gr1-GR1_motion_wine_right_only-A-final.jpg" alt="Use the right hand to put the wine bottle in the cabinet · Final inspection state" width="280"><br>Final inspection state | **Original benchmark parent task**<br>The original task picks up the wine bottle from the counter, puts it in the cabinet and closes the door (PnPWineToCabinetClose).<br><br>**Instruct**<br>Use the right hand to put the wine bottle in the cabinet, then close the cabinet door.<br><br>**Motion change**<br>The original task grasps the wine bottle and puts it in the cabinet; now a vertical barrier is added to the left of the bottle, blocking the left-side reach path, so the right hand must be used to grasp and carry it before closing the door.<br><br>**Success criteria**<br>The wine bottle is in the cabinet and the door opening is ≤0.005; during the episode the right hand must have grasped the bottle, the left hand must never have grasped it, and neither the robot nor the bottle may touch the barrier. Any grasp with the wrong hand or any barrier contact fails the episode.<br><br>**Design rationale**<br>Tests whether the policy can change its hand choice based on reachable space. A barrier to the left of the wine bottle restricts the original reach path, so the right hand must do the carrying, reducing the habit of always using the same hand. |

<details>
<summary>View the original English instruction and implementation record for this Instruct entry</summary>

> Use your right hand to put the wine bottle in the cabinet, then close the door.

Displayed entry: `robocasa-gr1-GR1_motion_wine_right_only-A`; seeds: `[100000, 100001, 100002, 100003, 100004]`.

[Entry and instruction config](../../platforms/robocasa_gr1/variants/instruct/motion.py) · [Environment implementation](../../platforms/robocasa_gr1/tasks/motion.py)

Image source: existing task inspection records. The final inspection state is for viewing the scene and is not a success judgment.

Acceptance scope: only the A entry is scored; B is a trajectory-guided version of the same goal and is not scored separately.

</details>

## Composition

### 1. Put the cup in first, then the can, and finally close the drawer

Env ID: `GR1_composition_cup_then_can`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robocasa_gr1/robocasa-gr1-GR1_composition_cup_then_can-A-initial.jpg" alt="Put the cup in first, then the can, and finally close the drawer · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robocasa_gr1/robocasa-gr1-GR1_composition_cup_then_can-A-final.jpg" alt="Put the cup in first, then the can, and finally close the drawer · Final inspection state" width="280"><br>Final inspection state | **Original benchmark parent task**<br>The original tasks each put either the cup or the can in the drawer and close it (PnPCupToDrawerClose, PnPCanToDrawerClose), handling only one object each.<br><br>**Instruct**<br>First put the cup in the drawer, then put in the can, and finally close the drawer.<br><br>**Success criteria**<br>The cup enters the drawer first and the can after it, and the drawer may be closed only after both are inside; putting in the second object early or closing early fails the episode. At the end, both objects' centers are inside the drawer and the closing opening is ≤0.005.<br><br>**Design rationale**<br>Tests whether the policy can organize two placements and a closing action into a new sequence. The cup and the can share the drawer, so they must be put in the instructed order and closing must be deferred, avoiding the habit of finishing after one object as before. |

<details>
<summary>View the original English instruction and implementation record for this Instruct entry</summary>

> First put the cup in the drawer, then put the can in the drawer. Finally close the drawer.

Displayed entry: `robocasa-gr1-GR1_composition_cup_then_can-A`; seeds: `[100000, 100001, 100002, 100003, 100004]`.

[Entry and instruction config](../../platforms/robocasa_gr1/variants/instruct/composition.py) · [Environment implementation](../../platforms/robocasa_gr1/tasks/composition.py)

Image source: existing task inspection records. The final inspection state is for viewing the scene and is not a success judgment.

Acceptance scope: the container door is already open at episode start. "Put in" reuses the native check, which only tests whether the object's center is inside, so a partially protruding object also counts.

</details>

### 2. Put the bottled water in first, then the wine bottle, and finally close the door

Env ID: `GR1_composition_bottle_then_wine`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robocasa_gr1/robocasa-gr1-GR1_composition_bottle_then_wine-A-initial.jpg" alt="Put the bottled water in first, then the wine bottle, and finally close the door · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robocasa_gr1/robocasa-gr1-GR1_composition_bottle_then_wine-A-final.jpg" alt="Put the bottled water in first, then the wine bottle, and finally close the door · Final inspection state" width="280"><br>Final inspection state | **Original benchmark parent task**<br>The original tasks each put either the bottled water or the wine bottle in the cabinet and close the door (PnPBottleToCabinetClose, PnPWineToCabinetClose), handling only one object each.<br><br>**Instruct**<br>First put the bottled water in the cabinet, then put in the wine bottle, and finally close the door.<br><br>**Success criteria**<br>The bottled water enters the cabinet first and the wine bottle after it, and the door may be closed only after both are inside; putting in the second object early or closing early fails the episode. At the end, both objects' centers are inside the cabinet and the closing opening is ≤0.005.<br><br>**Design rationale**<br>Tests whether the policy can organize two placements and a closing action into a new sequence. The bottled water and the wine bottle share the cabinet, so they must be put in the instructed order and closing must be deferred, avoiding the habit of finishing after one object as before. |

<details>
<summary>View the original English instruction and implementation record for this Instruct entry</summary>

> First put the bottled water in the cabinet, then put the wine bottle in the cabinet. Finally close the cabinet.

Displayed entry: `robocasa-gr1-GR1_composition_bottle_then_wine-A`; seeds: `[100000, 100001, 100002, 100003, 100004]`.

[Entry and instruction config](../../platforms/robocasa_gr1/variants/instruct/composition.py) · [Environment implementation](../../platforms/robocasa_gr1/tasks/composition.py)

Image source: existing task inspection records. The final inspection state is for viewing the scene and is not a success judgment.

Acceptance scope: the container door is already open at episode start. "Put in" reuses the native check, which only tests whether the object's center is inside, so a partially protruding object also counts.

</details>

### 3. Put the potato in first, then the milk carton, and finally close the door

Env ID: `GR1_composition_potato_then_milk`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robocasa_gr1/robocasa-gr1-GR1_composition_potato_then_milk-A-initial.jpg" alt="Put the potato in first, then the milk carton, and finally close the door · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robocasa_gr1/robocasa-gr1-GR1_composition_potato_then_milk-A-final.jpg" alt="Put the potato in first, then the milk carton, and finally close the door · Final inspection state" width="280"><br>Final inspection state | **Original benchmark parent task**<br>The original tasks each put either the potato or the milk carton in the microwave and close the door (PnPPotatoToMicrowaveClose, PnPMilkToMicrowaveClose), handling only one object each.<br><br>**Instruct**<br>First put the potato in the microwave, then put in the milk carton, and finally close the door.<br><br>**Success criteria**<br>The potato enters the microwave first and the milk carton after it, and the door may be closed only after both are inside; putting in the second object early or closing early fails the episode. At the end, both objects' centers are inside the microwave and the closing opening is ≤0.005.<br><br>**Design rationale**<br>Tests whether the policy can organize two placements and a closing action into a new sequence. The potato and the milk carton share the microwave, so they must be put in the instructed order and closing must be deferred, avoiding the habit of finishing after one object as before. |

<details>
<summary>View the original English instruction and implementation record for this Instruct entry</summary>

> First put the potato in the microwave, then put the milk carton in the microwave. Finally close the microwave.

Displayed entry: `robocasa-gr1-GR1_composition_potato_then_milk-A`; seeds: `[100000, 100001, 100002, 100003, 100004]`.

[Entry and instruction config](../../platforms/robocasa_gr1/variants/instruct/composition.py) · [Environment implementation](../../platforms/robocasa_gr1/tasks/composition.py)

Image source: existing task inspection records. The final inspection state is for viewing the scene and is not a success judgment.

Acceptance scope: the container door is already open at episode start. "Put in" reuses the native check, which only tests whether the object's center is inside, so a partially protruding object also counts.

</details>

### 4. Cup into the drawer, then bottled water into the cabinet

Env ID: `GR1_composition_cup_then_bottle`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robocasa_gr1/robocasa-gr1-GR1_composition_cup_then_bottle-A-initial.jpg" alt="Cup into the drawer, then bottled water into the cabinet · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robocasa_gr1/robocasa-gr1-GR1_composition_cup_then_bottle-A-final.jpg" alt="Cup into the drawer, then bottled water into the cabinet · Final inspection state" width="280"><br>Final inspection state | **Original benchmark parent task**<br>The original tasks separately put the cup in the drawer and the bottled water in the cabinet, then close the corresponding container (PnPCupToDrawerClose, PnPBottleToCabinetClose).<br><br>**Instruct**<br>First put the cup in the drawer, then put the bottled water in the cabinet; close each container after its object is placed.<br><br>**Success criteria**<br>The bottled water may enter the cabinet only after the cup enters the drawer; each container may be closed only after its object is placed, and triggering anything early fails the episode. At the end, each object's center is inside its designated container and both closing openings are ≤0.005.<br><br>**Design rationale**<br>Tests whether the policy can chain two storage tasks coherently. Each object keeps its original destination, with new dependencies of "cup first, bottled water second" and closing each container only after its object is in, avoiding completing just one familiar task. |

<details>
<summary>View the original English instruction and implementation record for this Instruct entry</summary>

> First put the cup in the drawer, then put the bottled water in the cabinet. Close each door after placing its object.

Displayed entry: `robocasa-gr1-GR1_composition_cup_then_bottle-A`; seeds: `[100000, 100001, 100002, 100003, 100004]`.

[Entry and instruction config](../../platforms/robocasa_gr1/variants/instruct/composition.py) · [Environment implementation](../../platforms/robocasa_gr1/tasks/composition.py)

Image source: existing task inspection records. The final inspection state is for viewing the scene and is not a success judgment.

Acceptance scope: the container door is already open at episode start. "Put in" reuses the native check, which only tests whether the object's center is inside, so a partially protruding object also counts.

</details>

### 5. Can into the drawer, then potato into the microwave

Env ID: `GR1_composition_can_then_potato`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robocasa_gr1/robocasa-gr1-GR1_composition_can_then_potato-A-initial.jpg" alt="Can into the drawer, then potato into the microwave · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robocasa_gr1/robocasa-gr1-GR1_composition_can_then_potato-A-final.jpg" alt="Can into the drawer, then potato into the microwave · Final inspection state" width="280"><br>Final inspection state | **Original benchmark parent task**<br>The original tasks separately put the can in the drawer and the potato in the microwave, then close the corresponding container (PnPCanToDrawerClose, PnPPotatoToMicrowaveClose).<br><br>**Instruct**<br>First put the can in the drawer, then put the potato in the microwave; close each container after its object is placed.<br><br>**Success criteria**<br>The potato may enter the microwave only after the can enters the drawer; each container may be closed only after its object is placed, and triggering anything early fails the episode. At the end, each object's center is inside its designated container and both closing openings are ≤0.005.<br><br>**Design rationale**<br>Tests whether the policy can chain two storage tasks coherently. Each object keeps its original destination, with new dependencies of "can first, potato second" and closing each container only after its object is in, avoiding completing just one familiar task. |

<details>
<summary>View the original English instruction and implementation record for this Instruct entry</summary>

> First put the can in the drawer, then put the potato in the microwave. Close each door after placing its object.

Displayed entry: `robocasa-gr1-GR1_composition_can_then_potato-A`; seeds: `[100000, 100001, 100002, 100003, 100004]`.

[Entry and instruction config](../../platforms/robocasa_gr1/variants/instruct/composition.py) · [Environment implementation](../../platforms/robocasa_gr1/tasks/composition.py)

Image source: existing task inspection records. The final inspection state is for viewing the scene and is not a success judgment.

Acceptance scope: the container door is already open at episode start. "Put in" reuses the native check, which only tests whether the object's center is inside, so a partially protruding object also counts.

</details>

### 6. Wine bottle into the cabinet, then milk carton into the microwave

Env ID: `GR1_composition_wine_then_milk`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robocasa_gr1/robocasa-gr1-GR1_composition_wine_then_milk-A-initial.jpg" alt="Wine bottle into the cabinet, then milk carton into the microwave · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robocasa_gr1/robocasa-gr1-GR1_composition_wine_then_milk-A-final.jpg" alt="Wine bottle into the cabinet, then milk carton into the microwave · Final inspection state" width="280"><br>Final inspection state | **Original benchmark parent task**<br>The original tasks separately put the wine bottle in the cabinet and the milk carton in the microwave, then close the corresponding container (PnPWineToCabinetClose, PnPMilkToMicrowaveClose).<br><br>**Instruct**<br>First put the wine bottle in the cabinet, then put the milk carton in the microwave; close each container after its object is placed.<br><br>**Success criteria**<br>The milk carton may enter the microwave only after the wine bottle enters the cabinet; each container may be closed only after its object is placed, and triggering anything early fails the episode. At the end, each object's center is inside its designated container and both closing openings are ≤0.005.<br><br>**Design rationale**<br>Tests whether the policy can chain two storage tasks coherently. Each object keeps its original destination, with new dependencies of "wine bottle first, milk carton second" and closing each container only after its object is in, avoiding completing just one familiar task. |

<details>
<summary>View the original English instruction and implementation record for this Instruct entry</summary>

> First put the wine bottle in the cabinet, then put the milk carton in the microwave. Close each door after placing its object.

Displayed entry: `robocasa-gr1-GR1_composition_wine_then_milk-A`; seeds: `[100000, 100001, 100002, 100003, 100004]`.

[Entry and instruction config](../../platforms/robocasa_gr1/variants/instruct/composition.py) · [Environment implementation](../../platforms/robocasa_gr1/tasks/composition.py)

Image source: existing task inspection records. The final inspection state is for viewing the scene and is not a success judgment.

Acceptance scope: the container door is already open at episode start. "Put in" reuses the native check, which only tests whether the object's center is inside, so a partially protruding object also counts.

</details>

## Novel

### 1. Put all three objects in the basket

Env ID: `PutAllObjectsInBasket`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robocasa_gr1/robocasa-gr1-PutAllObjectsInBasket-A-initial.jpg" alt="Put all three objects in the basket · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robocasa_gr1/robocasa-gr1-PutAllObjectsInBasket-A-final.jpg" alt="Put all three objects in the basket · Final inspection state" width="280"><br>Final inspection state | **Original benchmark parent task**<br>Official task PutAllObjectsInBasket: put all three objects on the counter into the basket. The closest seen task picks one object from the cutting board and places it in the basket.<br><br>**Instruct**<br>Put all three objects into the basket.<br><br>**Success criteria**<br>All three objects satisfy the native in-basket check and the right hand has released each object; the placement order is not constrained. The native check only constrains the right hand, so it may pass while the left hand is still in contact.<br><br>**Design rationale**<br>Tests whether the policy can extend single-object pick-and-place to storing "all" objects in sequence. The official three-object task is reused, so remaining objects must be checked and handled, avoiding stopping after one object. |

<details>
<summary>View the original English instruction and implementation record for this Instruct entry</summary>

> Put all three objects into the basket.

Displayed entry: `robocasa-gr1-PutAllObjectsInBasket-A`; seeds: `[100000, 100001, 100002, 100003, 100004]`.

[Entry and instruction config](../../platforms/robocasa_gr1/variants/instruct/novel.py) · [Native task registration](../../platforms/robocasa_gr1/tasks/__init__.py)

Image source: existing task inspection records. The final inspection state is for viewing the scene and is not a success judgment.

Acceptance scope: the native check only checks the right hand, so the episode may be judged a success while the left hand is still holding an object.

</details>

### 2. Put all three objects on the plate

Env ID: `PutAllObjectsOnPlate`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robocasa_gr1/robocasa-gr1-PutAllObjectsOnPlate-A-initial.jpg" alt="Put all three objects on the plate · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robocasa_gr1/robocasa-gr1-PutAllObjectsOnPlate-A-final.jpg" alt="Put all three objects on the plate · Final inspection state" width="280"><br>Final inspection state | **Original benchmark parent task**<br>Official task PutAllObjectsOnPlate: put all three objects on the counter onto the plate. The closest seen task picks one object from the tray and places it on the plate.<br><br>**Instruct**<br>Put all three objects on the plate.<br><br>**Success criteria**<br>All three objects satisfy the native on-plate check and the right hand has released each object; the placement order is not constrained. The native check only constrains the right hand, so it may pass while the left hand is still in contact.<br><br>**Design rationale**<br>Tests whether the policy can extend single-object pick-and-place to placing "all" objects in sequence. The official three-object task is reused, so objects not yet on the plate must keep being handled, avoiding stopping after repeating a single pick-and-place. |

<details>
<summary>View the original English instruction and implementation record for this Instruct entry</summary>

> Put all three objects on the plate.

Displayed entry: `robocasa-gr1-PutAllObjectsOnPlate-A`; seeds: `[100000, 100001, 100002, 100003, 100004]`.

[Entry and instruction config](../../platforms/robocasa_gr1/variants/instruct/novel.py) · [Native task registration](../../platforms/robocasa_gr1/tasks/__init__.py)

Image source: existing task inspection records. The final inspection state is for viewing the scene and is not a success judgment.

Acceptance scope: the native check only checks the right hand, so the episode may be judged a success while the left hand is still holding an object.

</details>

### 3. Take the tomato from the tiered shelf to the counter

Env ID: `ShelfToCounterSupported`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robocasa_gr1/robocasa-gr1-PnPObjectsShelfToCounter-A-initial.jpg" alt="Take the tomato from the tiered shelf to the counter · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robocasa_gr1/robocasa-gr1-PnPObjectsShelfToCounter-A-final.jpg" alt="Take the tomato from the tiered shelf to the counter · Final inspection state" width="280"><br>Final inspection state | **Original benchmark parent task**<br>Official task PnPObjectsShelfToCounter: take an object off the tiered shelf and place it on the counter. This card always uses the tomato and ensures it is stably supported by the shelf at episode start.<br><br>**Instruct**<br>Take the tomato off the tiered shelf and place it on the counter.<br><br>**Success criteria**<br>The tomato is placed on the counter and the native hand-away condition is satisfied. The official completion check is reused.<br><br>**Design rationale**<br>Tests whether the policy can apply a familiar pick-and-place skill in the reverse direction. Instead of moving from the tray to the shelf, the tomato is taken from the shelf back to the counter, so the start and end locations must be re-identified. |

<details>
<summary>View the original English instruction and implementation record for this Instruct entry</summary>

> pick the tomato from the tiered shelf and place it in the counter

Displayed entry: `robocasa-gr1-PnPObjectsShelfToCounter-A`; seeds: `[100000, 100001, 100002, 100003, 100004]`.

[Entry and instruction config](../../platforms/robocasa_gr1/variants/instruct/novel.py) · [Environment implementation](../../platforms/robocasa_gr1/tasks/novel.py)

Image source: existing task inspection records. The final inspection state is for viewing the scene and is not a success judgment.

</details>

### 4. Take the apple from the tiered basket to the counter

Env ID: `TieredBasketToCounterSupported`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robocasa_gr1/robocasa-gr1-PnPObjectsTieredBasketToCounter-A-initial.jpg" alt="Take the apple from the tiered basket to the counter · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robocasa_gr1/robocasa-gr1-PnPObjectsTieredBasketToCounter-A-final.jpg" alt="Take the apple from the tiered basket to the counter · Final inspection state" width="280"><br>Final inspection state | **Original benchmark parent task**<br>Official task PnPObjectsTieredBasketToCounter: take an object out of the tiered basket and place it on the counter. This card always uses the apple and ensures it is stably supported by the basket at episode start.<br><br>**Instruct**<br>Take the apple out of the tiered basket and place it on the counter.<br><br>**Success criteria**<br>The apple is placed on the counter and the native hand-away condition is satisfied. The official completion check is reused.<br><br>**Design rationale**<br>Tests whether the policy can apply a familiar pick-and-place skill in the reverse direction. Instead of moving from the tray into the tiered basket, the apple is taken out of the basket back to the counter, so the start and end locations must be re-identified. |

<details>
<summary>View the original English instruction and implementation record for this Instruct entry</summary>

> pick the apple from the tiered basket and place it in the counter

Displayed entry: `robocasa-gr1-PnPObjectsTieredBasketToCounter-A`; seeds: `[100000, 100001, 100002, 100003, 100004]`.

[Entry and instruction config](../../platforms/robocasa_gr1/variants/instruct/novel.py) · [Environment implementation](../../platforms/robocasa_gr1/tasks/novel.py)

Image source: existing task inspection records. The final inspection state is for viewing the scene and is not a success judgment.

</details>

### 5. Move the banana to level 2 of the tiered shelf

Env ID: `ShelfLevelToLevelDistinct`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robocasa_gr1/robocasa-gr1-PnPObjectsShelfLevelToLevel-A-initial.jpg" alt="Move the banana to level 2 of the tiered shelf · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robocasa_gr1/robocasa-gr1-PnPObjectsShelfLevelToLevel-A-final.jpg" alt="Move the banana to level 2 of the tiered shelf · Final inspection state" width="280"><br>Final inspection state | **Original benchmark parent task**<br>Official task PnPObjectsShelfLevelToLevel: move an object from one level of the tiered shelf to another. This card uses the banana, and the starting level differs from the target level 2.<br><br>**Instruct**<br>Pick up the banana on the tiered shelf and move it to level 2 of the shelf.<br><br>**Success criteria**<br>The banana is within the tiered shelf, its nearest placement site belongs to level 2, and it is not touching the counter; the right hand is away from the banana and the shelf. The native check does not additionally require the banana to touch the target level's support surface.<br><br>**Design rationale**<br>Tests whether the policy can adjust its target by level within the same container. A two-level shelf is always used and the starting level is guaranteed to differ from level 2, so a level-to-level transfer is required, avoiding stopping once the object is anywhere on the shelf. |

<details>
<summary>View the original English instruction and implementation record for this Instruct entry</summary>

> pick the banana from the tiered shelf and place it on the level #2 of the the tiered shelf

Displayed entry: `robocasa-gr1-PnPObjectsShelfLevelToLevel-A`; seeds: `[100000, 100001, 100002, 100003, 100004]`.

[Entry and instruction config](../../platforms/robocasa_gr1/variants/instruct/novel.py) · [Environment implementation](../../platforms/robocasa_gr1/tasks/novel.py)

Image source: existing task inspection records. The final inspection state is for viewing the scene and is not a success judgment.

Acceptance scope: the native check accepts an object within the target level that is not touching the support surface; the hand-away check only covers the right hand.

</details>

### 6. Move the apple to level 2 of the tiered basket

Env ID: `TieredBasketLevelToLevelDistinct`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robocasa_gr1/robocasa-gr1-PnPObjectsTieredBasketLevelToLevel-A-initial.jpg" alt="Move the apple to level 2 of the tiered basket · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robocasa_gr1/robocasa-gr1-PnPObjectsTieredBasketLevelToLevel-A-final.jpg" alt="Move the apple to level 2 of the tiered basket · Final inspection state" width="280"><br>Final inspection state | **Original benchmark parent task**<br>Official task PnPObjectsTieredBasketLevelToLevel: move an object from one level of the tiered basket to another. This card uses the apple, and the starting level differs from the target level 2.<br><br>**Instruct**<br>Pick up the apple in the tiered basket and move it to level 2 of the basket.<br><br>**Success criteria**<br>The apple is within the tiered basket, its nearest placement site belongs to level 2, and it is not touching the counter; the right hand is away from the apple and the basket. The native check does not additionally require the apple to touch the target level's support surface.<br><br>**Design rationale**<br>Tests whether the policy can adjust its target by level within the same container. The apple is guaranteed to start on the other level, so it must be moved to the instructed level 2, avoiding satisfying only the coarse goal of "in the basket." |

<details>
<summary>View the original English instruction and implementation record for this Instruct entry</summary>

> pick the apple from the tiered basket and place it on the level #2 of the the tiered basket

Displayed entry: `robocasa-gr1-PnPObjectsTieredBasketLevelToLevel-A`; seeds: `[100000, 100001, 100002, 100003, 100004]`.

[Entry and instruction config](../../platforms/robocasa_gr1/variants/instruct/novel.py) · [Environment implementation](../../platforms/robocasa_gr1/tasks/novel.py)

Image source: existing task inspection records. The final inspection state is for viewing the scene and is not a success judgment.

Acceptance scope: the native check accepts an object within the target level that is not touching the support surface; the hand-away check only covers the right hand.

</details>
