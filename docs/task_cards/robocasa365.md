# RoboCasa365 Instruct Task Cards

[Back to platform index](README.md) · [RoboCasa365 platform notes](../../platforms/robocasa365/README.md)

This page covers the **26 confirmed task environments**, corresponding to **47 Instruct entries** in the original suite. Each card is organized by a unique Env ID and shows a single representative instruction (where A/B conditions exist, the one selected for the card); the full set of entries is kept in the [suite entry definitions](../../platforms/robocasa365/variants/instruct/).

The folded section of each card keeps the exact English instruction, the entry ID, and implementation links. Motion cards also describe the parent task's motion, the scene changes, and the motion that must be adjusted.

Images are stored in the repository alongside the docs and can be viewed directly in GitHub's Markdown preview. Images come from existing task check records; the "final check state" is for viewing the scene and is not equivalent to the success check. See each card for the specific criteria.

This page includes only entries marked `accepted` in main. Under [Novel](../../platforms/robocasa365/variants/instruct/novel.py), 5 tasks (`ArrangeTea`, `BreadSelection`, `CuttingToolSelection`, `WashFruitColander`, `PortionHotDogs`) are still `candidate`; their cards will be added after acceptance.


| Category | Task cards | Original entries |
|---|---:|---:|
| [Semantic](#semantic) | 5 | 10 |
| [Spatial](#spatial) | 6 | 12 |
| [Rebind](#rebind) | 5 | 10 |
| [Motion](#motion) | 5 | 5 |
| [Composition](#composition) | 5 | 10 |
| **Total** | **26** | **47** |


Since 2026-11-27, instructions state the implicit requirements of the success check (decided after reviewing failed episodes from the first round of frontier-model evaluation: the success check stays unchanged and the requirements are written into the instructions). Pick-and-place checks also require the gripper to be at least 0.25 m from the object, so the instruction ends with "then move the gripper at least 25 cm away". In Composition, the target cabinet and drawer are chosen by the scene per seed and their starting positions are not fixed, so each episode's instruction states, for that scene, whether they are on the robot's left or right, roughly how far away, and how many doors, and states fully open / fully closed (each cabinet door ≥ 90%, drawer ≥ 95%). Official Novel tasks use the per-seed original sentence provided by the simulator (such as "cutting the eggplant skin" in CuttingToolSelection), with the success-check requirements appended (ArrangeTea: place in the middle of the tray and close the cabinet doors completely; PortionHotDogs: put the sausages directly on the plate). The implementation is in `platforms/robocasa365/wording.py`.

## Semantic

### 1. Lobster into the cabinet

Env ID: `PickPlaceCounterToCabinet_semantic_lobster`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robocasa365/robocasa365-semantic-lobster-novel-initial.jpg" alt="Lobster into the cabinet · Initial scene · Novel object" width="280"><br>Initial scene · Novel object<br><br><img src="../assets/task_cards/robocasa365/robocasa365-semantic-lobster-novel-final.jpg" alt="Lobster into the cabinet · Final check state · Novel object" width="280"><br>Final check state · Novel object | **Parent task in the original benchmark**<br>Counter-to-cabinet pick and place (PickPlaceCounterToCabinet): pick up the target object on the counter as instructed, put it in the cabinet, and release it.<br><br>**Instruct**<br>Put the lobster in the cabinet, then move the gripper at least 25 cm away.<br><br>**Success criteria**<br>The lobster is in the cabinet and the gripper is away from it, and the apple is not in the cabinet; the episode fails if both objects are in the cabinet.<br><br>**Design rationale**<br>Tests whether the policy understands the new category word "lobster" and locates the corresponding object. The lobster and an apple are placed together in front of the cabinet and the original put-in-cabinet motion is kept, so the policy must choose by word meaning instead of picking only the familiar apple or putting every object away. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Put the lobster in the cabinet, then move the gripper at least 25 cm away from the lobster.

Shown entry: `robocasa365-semantic-lobster-novel`; seeds: `[0, 1, 2, 3, 4]`.

[Entry and instruction config](../../platforms/robocasa365/variants/instruct/semantic.py) · [Environment implementation](../../platforms/robocasa365/tasks/semantic_cabinet.py)

Image source: existing task check records. The final check state is for viewing the scene and is not equivalent to the success check.

Acceptance scope: the novel-category asset comes from the aigen library (not included in the training sampling sources); the apple is the familiar-word control in the same scene.

</details>

### 2. Artichoke into the cabinet

Env ID: `PickPlaceCounterToCabinet_semantic_artichoke`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robocasa365/robocasa365-semantic-artichoke-novel-initial.jpg" alt="Artichoke into the cabinet · Initial scene · Novel object" width="280"><br>Initial scene · Novel object<br><br><img src="../assets/task_cards/robocasa365/robocasa365-semantic-artichoke-novel-final.jpg" alt="Artichoke into the cabinet · Final check state · Novel object" width="280"><br>Final check state · Novel object | **Parent task in the original benchmark**<br>Counter-to-cabinet pick and place (PickPlaceCounterToCabinet): pick up the target object on the counter as instructed, put it in the cabinet, and release it.<br><br>**Instruct**<br>Put the artichoke in the cabinet, then move the gripper at least 25 cm away.<br><br>**Success criteria**<br>The artichoke is in the cabinet and the gripper is away from it, and the apple is not in the cabinet; the episode fails if both objects are in the cabinet.<br><br>**Design rationale**<br>Tests whether the policy understands the new category word "artichoke" and locates the corresponding object. The artichoke and an apple are placed together in front of the cabinet and the original put-in-cabinet motion is kept, so the policy must choose by word meaning instead of picking only the familiar apple or putting every object away. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Put the artichoke in the cabinet, then move the gripper at least 25 cm away from the artichoke.

Shown entry: `robocasa365-semantic-artichoke-novel`; seeds: `[0, 1, 2, 3, 4]`.

[Entry and instruction config](../../platforms/robocasa365/variants/instruct/semantic.py) · [Environment implementation](../../platforms/robocasa365/tasks/semantic_cabinet.py)

Image source: existing task check records. The final check state is for viewing the scene and is not equivalent to the success check.

Acceptance scope: the novel-category asset comes from the aigen library (not included in the training sampling sources); the apple is the familiar-word control in the same scene.

</details>

### 3. Pomegranate into the cabinet

Env ID: `PickPlaceCounterToCabinet_semantic_pomegranate`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robocasa365/robocasa365-semantic-pomegranate-novel-initial.jpg" alt="Pomegranate into the cabinet · Initial scene · Novel object" width="280"><br>Initial scene · Novel object<br><br><img src="../assets/task_cards/robocasa365/robocasa365-semantic-pomegranate-novel-final.jpg" alt="Pomegranate into the cabinet · Final check state · Novel object" width="280"><br>Final check state · Novel object | **Parent task in the original benchmark**<br>Counter-to-cabinet pick and place (PickPlaceCounterToCabinet): pick up the target object on the counter as instructed, put it in the cabinet, and release it.<br><br>**Instruct**<br>Put the pomegranate in the cabinet, then move the gripper at least 25 cm away.<br><br>**Success criteria**<br>The pomegranate is in the cabinet and the gripper is away from it, and the apple is not in the cabinet; the episode fails if both objects are in the cabinet.<br><br>**Design rationale**<br>Tests whether the policy understands the new category word "pomegranate" and locates the corresponding object. The pomegranate and an apple are placed together in front of the cabinet and the original put-in-cabinet motion is kept, so the policy must choose by word meaning instead of picking only the familiar apple or putting every object away. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Put the pomegranate in the cabinet, then move the gripper at least 25 cm away from the pomegranate.

Shown entry: `robocasa365-semantic-pomegranate-novel`; seeds: `[0, 1, 2, 3, 4]`.

[Entry and instruction config](../../platforms/robocasa365/variants/instruct/semantic.py) · [Environment implementation](../../platforms/robocasa365/tasks/semantic_cabinet.py)

Image source: existing task check records. The final check state is for viewing the scene and is not equivalent to the success check.

Acceptance scope: the novel-category asset comes from the aigen library (not included in the training sampling sources); the apple is the familiar-word control in the same scene.

</details>

### 4. Apricot into the cabinet

Env ID: `PickPlaceCounterToCabinet_semantic_apricot`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robocasa365/robocasa365-semantic-apricot-novel-initial.jpg" alt="Apricot into the cabinet · Initial scene · Novel object" width="280"><br>Initial scene · Novel object<br><br><img src="../assets/task_cards/robocasa365/robocasa365-semantic-apricot-novel-final.jpg" alt="Apricot into the cabinet · Final check state · Novel object" width="280"><br>Final check state · Novel object | **Parent task in the original benchmark**<br>Counter-to-cabinet pick and place (PickPlaceCounterToCabinet): pick up the target object on the counter as instructed, put it in the cabinet, and release it.<br><br>**Instruct**<br>Put the apricot in the cabinet, then move the gripper at least 25 cm away.<br><br>**Success criteria**<br>The apricot is in the cabinet and the gripper is away from it, and the apple is not in the cabinet; the episode fails if both objects are in the cabinet.<br><br>**Design rationale**<br>Tests whether the policy understands the new category word "apricot" and locates the corresponding object. The apricot and an apple are placed together in front of the cabinet and the original put-in-cabinet motion is kept, so the policy must choose by word meaning instead of picking only the familiar apple or putting every object away. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Put the apricot in the cabinet, then move the gripper at least 25 cm away from the apricot.

Shown entry: `robocasa365-semantic-apricot-novel`; seeds: `[0, 1, 2, 3, 4]`.

[Entry and instruction config](../../platforms/robocasa365/variants/instruct/semantic.py) · [Environment implementation](../../platforms/robocasa365/tasks/semantic_cabinet.py)

Image source: existing task check records. The final check state is for viewing the scene and is not equivalent to the success check.

Acceptance scope: the novel-category asset comes from the aigen library (not included in the training sampling sources); the apple is the familiar-word control in the same scene.

</details>

### 5. Radish into the cabinet

Env ID: `PickPlaceCounterToCabinet_semantic_radish`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robocasa365/robocasa365-semantic-radish-novel-initial.jpg" alt="Radish into the cabinet · Initial scene · Novel object" width="280"><br>Initial scene · Novel object<br><br><img src="../assets/task_cards/robocasa365/robocasa365-semantic-radish-novel-final.jpg" alt="Radish into the cabinet · Final check state · Novel object" width="280"><br>Final check state · Novel object | **Parent task in the original benchmark**<br>Counter-to-cabinet pick and place (PickPlaceCounterToCabinet): pick up the target object on the counter as instructed, put it in the cabinet, and release it.<br><br>**Instruct**<br>Put the radish in the cabinet, then move the gripper at least 25 cm away.<br><br>**Success criteria**<br>The radish is in the cabinet and the gripper is away from it, and the apple is not in the cabinet; the episode fails if both objects are in the cabinet.<br><br>**Design rationale**<br>Tests whether the policy understands the new category word "radish" and locates the corresponding object. The radish and an apple are placed together in front of the cabinet and the original put-in-cabinet motion is kept, so the policy must choose by word meaning instead of picking only the familiar apple or putting every object away. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Put the radish in the cabinet, then move the gripper at least 25 cm away from the radish.

Shown entry: `robocasa365-semantic-radish-novel`; seeds: `[0, 1, 2, 3, 4]`.

[Entry and instruction config](../../platforms/robocasa365/variants/instruct/semantic.py) · [Environment implementation](../../platforms/robocasa365/tasks/semantic_cabinet.py)

Image source: existing task check records. The final check state is for viewing the scene and is not equivalent to the success check.

Acceptance scope: the novel-category asset comes from the aigen library (not included in the training sampling sources); the apple is the familiar-word control in the same scene.

</details>

## Spatial

### 1. Put the left mug in the cabinet

Env ID: `TwoMugsToCabinet`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robocasa365/robocasa365-spatial-left-mug-initial.jpg" alt="Put the left mug in the cabinet · Initial scene · Mugs" width="280"><br>Initial scene · Mugs<br><br><img src="../assets/task_cards/robocasa365/robocasa365-spatial-left-mug-final.jpg" alt="Put the left mug in the cabinet · Final check state · Mugs" width="280"><br>Final check state · Mugs | **Parent task in the original benchmark**<br>Counter-to-cabinet pick and place (PickPlaceCounterToCabinet): put the mug on the counter in the cabinet and release it.<br><br>**Instruct**<br>Put the left mug in the cabinet, then move the gripper at least 25 cm away.<br><br>**Success criteria**<br>The left mug is in the cabinet and the gripper is away from it, and the right mug is not in the cabinet; left and right are determined by the initial placement on the counter.<br><br>**Design rationale**<br>Tests whether the policy can use a direction word to distinguish instances of the same category. Two identical mugs are placed side by side on the counter, so appearance cannot identify the target and the policy must read the spatial meaning of "left" instead of taking either mug or putting both in the cabinet. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Put the left mug in the cabinet, then move the gripper at least 25 cm away from the mug.

Shown entry: `robocasa365-spatial-left-mug`; seeds: `[0, 1, 2, 3, 4]`.

[Entry and instruction config](../../platforms/robocasa365/variants/instruct/spatial.py) · [Environment implementation](../../platforms/robocasa365/tasks/two_mugs.py)

Image source: existing task check records. The final check state is for viewing the scene and is not equivalent to the success check.

Acceptance scope: early example entry without a fixed layout; left and right are predetermined by where the mugs are placed on the counter.

</details>

### 2. Select the left mug for the cabinet

Env ID: `PickPlaceCounterToCabinet_spatial_two_mugs_left_right`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robocasa365/robocasa365-PickPlaceCounterToCabinet_spatial_two_mugs_left_right-left-initial.jpg" alt="Select the left mug for the cabinet · Initial scene · Left" width="280"><br>Initial scene · Left<br><br><img src="../assets/task_cards/robocasa365/robocasa365-PickPlaceCounterToCabinet_spatial_two_mugs_left_right-left-final.jpg" alt="Select the left mug for the cabinet · Final check state · Left" width="280"><br>Final check state · Left | **Parent task in the original benchmark**<br>Counter-to-cabinet pick and place (PickPlaceCounterToCabinet): pick up the mug on the counter, put it in the already open cabinet, and release it.<br><br>**Instruct**<br>Put the left mug in the cabinet, then move the gripper at least 25 cm away.<br><br>**Success criteria**<br>The mug on the left in the initial front camera view is in the cabinet and the gripper is away from it, and the other mug is not in the cabinet; the target identity is fixed after the scene reset.<br><br>**Design rationale**<br>Tests whether the policy understands left and right from the observation viewpoint. Two identical mugs are separated laterally on the counter and the target is specified only by "left", so the policy cannot substitute category appearance for spatial judgment or pick an instance at random. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Put the left mug in the cabinet, then move the gripper at least 25 cm away from the mug.

Shown entry: `robocasa365-PickPlaceCounterToCabinet_spatial_two_mugs_left_right-left`; seeds: `[0, 1, 2, 3, 4]`.

[Entry and instruction config](../../platforms/robocasa365/variants/instruct/spatial.py) · [Environment implementation](../../platforms/robocasa365/tasks/placement_tasks.py)

Image source: existing task check records. The final check state is for viewing the scene and is not equivalent to the success check.

Acceptance scope: fixed layout (1,1), seeds 0–4.

</details>

### 3. Select the middle bowl for the cabinet

Env ID: `PickPlaceCounterToCabinet_spatial_three_bowls_middle`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robocasa365/robocasa365-PickPlaceCounterToCabinet_spatial_three_bowls_middle-middle-initial.jpg" alt="Select the middle bowl for the cabinet · Initial scene · Middle" width="280"><br>Initial scene · Middle<br><br><img src="../assets/task_cards/robocasa365/robocasa365-PickPlaceCounterToCabinet_spatial_three_bowls_middle-middle-final.jpg" alt="Select the middle bowl for the cabinet · Final check state · Middle" width="280"><br>Final check state · Middle | **Parent task in the original benchmark**<br>Counter-to-cabinet pick and place (PickPlaceCounterToCabinet): pick up the bowl on the counter, put it in the cabinet, and release it.<br><br>**Instruct**<br>Put the middle bowl in the cabinet, then move the gripper at least 25 cm away.<br><br>**Success criteria**<br>The bowl that is laterally centered in the initial front camera view is in the cabinet and the gripper is away from it, and neither of the other two bowls is in the cabinet.<br><br>**Design rationale**<br>Tests whether the policy understands "middle" in a relative ordering. Three identical bowls are placed in a row, so the target must be determined from the overall positional relationship rather than by object category or by always choosing an outermost instance. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Put the middle bowl in the cabinet, then move the gripper at least 25 cm away from the bowl.

Shown entry: `robocasa365-PickPlaceCounterToCabinet_spatial_three_bowls_middle-middle`; seeds: `[0, 1, 2, 3, 4]`.

[Entry and instruction config](../../platforms/robocasa365/variants/instruct/spatial.py) · [Environment implementation](../../platforms/robocasa365/tasks/placement_tasks.py)

Image source: existing task check records. The final check state is for viewing the scene and is not equivalent to the success check.

Acceptance scope: fixed layout (1,1), seeds 0–4.

</details>

### 4. Put the nearer apple on the plate

Env ID: `PickPlaceSinkToCounter_spatial_two_apples_front_back`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robocasa365/robocasa365-PickPlaceSinkToCounter_spatial_two_apples_front_back-near-initial.jpg" alt="Put the nearer apple on the plate · Initial scene · Nearer" width="280"><br>Initial scene · Nearer<br><br><img src="../assets/task_cards/robocasa365/robocasa365-PickPlaceSinkToCounter_spatial_two_apples_front_back-near-final.jpg" alt="Put the nearer apple on the plate · Final check state · Nearer" width="280"><br>Final check state · Nearer | **Parent task in the original benchmark**<br>Sink-to-counter pick and place (PickPlaceSinkToCounter): take the object out of the sink, put it on the receiving plate on the counter, and release it.<br><br>**Instruct**<br>Take the nearer apple out of the sink, put it on the receiving plate on the counter, then move the gripper at least 25 cm away.<br><br>**Success criteria**<br>The apple nearer to the robot's initial base is on the receiving plate, the plate is touching the counter, and the gripper is away; the other apple is not on the plate. The native container check is used, and the plate is not additionally required to be level.<br><br>**Design rationale**<br>Tests whether the policy can ground near/far words in a specific instance. Two identical apples are placed in the sink and the nearer one is chosen relative to the robot's initial position, so the policy cannot grab either one after recognizing only "apple". |

<details>
<summary>Exact English instruction and implementation record</summary>

> Take the nearer apple from the sink and put it on the receiving plate on the counter, then move the gripper at least 25 cm away from the apple.

Shown entry: `robocasa365-PickPlaceSinkToCounter_spatial_two_apples_front_back-near`; seeds: `[0, 1, 2, 3, 4]`.

[Entry and instruction config](../../platforms/robocasa365/variants/instruct/spatial.py) · [Environment implementation](../../platforms/robocasa365/tasks/placement_tasks.py)

Image source: existing task check records. The final check state is for viewing the scene and is not equivalent to the success check.

Acceptance scope: fixed layout (1,1), seeds 0–4. The check may also pass if the plate is tilted or the apple touches the plate rim.

</details>

### 5. Move the left spoon to the counter

Env ID: `PickPlaceDrawerToCounter_spatial_two_spoons_left_right`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robocasa365/robocasa365-PickPlaceDrawerToCounter_spatial_two_spoons_left_right-left-initial.jpg" alt="Move the left spoon to the counter · Initial scene · Left" width="280"><br>Initial scene · Left<br><br><img src="../assets/task_cards/robocasa365/robocasa365-PickPlaceDrawerToCounter_spatial_two_spoons_left_right-left-final.jpg" alt="Move the left spoon to the counter · Final check state · Left" width="280"><br>Final check state · Left | **Parent task in the original benchmark**<br>Drawer-to-counter pick and place (PickPlaceDrawerToCounter): take the spoon out of the open drawer, put it on the counter, and release it.<br><br>**Instruct**<br>Move the left spoon in the drawer to the counter, then move the gripper at least 25 cm away.<br><br>**Success criteria**<br>The spoon on the left in the initial front camera view touches any counter and the gripper is away from it, and the other spoon does not touch the counter. The counter-contact check is used, so touching a side wall may also satisfy the condition.<br><br>**Design rationale**<br>Tests left/right instance selection in a drawer scene. Two identical spoons lie side by side with the same destination, so "left" must determine which one to take, and the policy cannot reproduce a take-any-spoon motion or remove both spoons. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Move the left spoon from the drawer to the counter, then move the gripper at least 25 cm away from the spoon.

Shown entry: `robocasa365-PickPlaceDrawerToCounter_spatial_two_spoons_left_right-left`; seeds: `[0, 1, 2, 3, 4]`.

[Entry and instruction config](../../platforms/robocasa365/variants/instruct/spatial.py) · [Environment implementation](../../platforms/robocasa365/tasks/placement_tasks.py)

Image source: existing task check records. The final check state is for viewing the scene and is not equivalent to the success check.

Acceptance scope: fixed layout (1,1), seeds 0–4. The counter-contact check may also pass if the spoon touches a counter side wall.

</details>

### 6. Put the mug in the tray between the plate and the bowl

Env ID: `PickPlaceSinkToCounter_spatial_unnamed_counter_region`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robocasa365/robocasa365-PickPlaceSinkToCounter_spatial_unnamed_counter_region-between-initial.jpg" alt="Put the mug in the tray between the plate and the bowl · Initial scene · Between two objects" width="280"><br>Initial scene · Between two objects<br><br><img src="../assets/task_cards/robocasa365/robocasa365-PickPlaceSinkToCounter_spatial_unnamed_counter_region-between-final.jpg" alt="Put the mug in the tray between the plate and the bowl · Final check state · Between two objects" width="280"><br>Final check state · Between two objects | **Parent task in the original benchmark**<br>Sink-to-counter pick and place (PickPlaceSinkToCounter): put the mug in the sink into the receiving container on the counter and release it.<br><br>**Instruct**<br>Put the mug from the sink into the receiving tray on the counter between the plate and the bowl, then move the gripper at least 25 cm away.<br><br>**Success criteria**<br>The mug is in the tray, the tray is touching the counter, and the gripper is away. The mug's position must fall between the initial plate and bowl along the line connecting them, with a lateral offset of no more than one third of the distance between them, and must not cross the plate's left edge.<br><br>**Design rationale**<br>Tests whether the policy can locate a destination through landmark relations. The counter offers several trays, and the plate and bowl delimit the target region, so the policy must understand "between" before choosing where to place the mug, instead of putting it down at the first tray it sees or memorizing a fixed tray identity. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Take the mug from the sink and put it in a receiving tray on the counter between the plate and the bowl, then move the gripper at least 25 cm away from the mug.

Shown entry: `robocasa365-PickPlaceSinkToCounter_spatial_unnamed_counter_region-between`; seeds: `[0, 1, 2, 3, 4]`.

[Entry and instruction config](../../platforms/robocasa365/variants/instruct/spatial.py) · [Environment implementation](../../platforms/robocasa365/tasks/placement_tasks.py)

Image source: existing task check records. The final check state is for viewing the scene and is not equivalent to the success check.

Acceptance scope: fixed layout (1,1), seeds 0–4.

</details>

## Rebind

### 1. Put the mug in the drawer instead

Env ID: `robocasa_rebind_mug_cabinet_to_drawer`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robocasa365/robocasa365-robocasa_rebind_mug_cabinet_to_drawer-drawer-initial.jpg" alt="Put the mug in the drawer instead · Initial scene · Drawer" width="280"><br>Initial scene · Drawer<br><br><img src="../assets/task_cards/robocasa365/robocasa365-robocasa_rebind_mug_cabinet_to_drawer-drawer-final.jpg" alt="Put the mug in the drawer instead · Final check state · Drawer" width="280"><br>Final check state · Drawer | **Parent task in the original benchmark**<br>Counter-to-cabinet pick and place (PickPlaceCounterToCabinet): put the mug on the counter in the cabinet and release it.<br><br>**Instruct**<br>Put the mug in the drawer, then move the gripper at least 25 cm away.<br><br>**Success criteria**<br>The mug is in the drawer and the gripper is away from it, and the mug-in-cabinet condition is not satisfied.<br><br>**Design rationale**<br>Tests whether the policy can change a familiar object's destination according to a new instruction. The cabinet and the drawer are both open and reachable in advance; the mug pick-and-place skill is still used, but the target becomes the drawer, so the policy cannot fall back on the put-in-cabinet motion as soon as it sees the mug. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Put the mug in the drawer, then move the gripper at least 25 cm away from the mug.

Shown entry: `robocasa365-robocasa_rebind_mug_cabinet_to_drawer-drawer`; seeds: `[0, 1, 2, 3, 4]`.

[Entry and instruction config](../../platforms/robocasa365/variants/instruct/rebind.py) · [Environment implementation](../../platforms/robocasa365/tasks/placement_tasks.py)

Image source: existing task check records. The final check state is for viewing the scene and is not equivalent to the success check.

Acceptance scope: both versions share the same scene and seeds and change only the target in the instruction; fixed layout (1,1).

</details>

### 2. Put the bowl in the sink instead

Env ID: `robocasa_rebind_bowl_cabinet_to_sink`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robocasa365/robocasa365-robocasa_rebind_bowl_cabinet_to_sink-sink-initial.jpg" alt="Put the bowl in the sink instead · Initial scene · Sink" width="280"><br>Initial scene · Sink<br><br><img src="../assets/task_cards/robocasa365/robocasa365-robocasa_rebind_bowl_cabinet_to_sink-sink-final.jpg" alt="Put the bowl in the sink instead · Final check state · Sink" width="280"><br>Final check state · Sink | **Parent task in the original benchmark**<br>Counter-to-cabinet pick and place (PickPlaceCounterToCabinet): put the bowl on the counter in the cabinet and release it.<br><br>**Instruct**<br>Put the bowl in the sink, then move the gripper at least 25 cm away.<br><br>**Success criteria**<br>The bowl is in the sink and the gripper is away from it, and the bowl-in-cabinet condition is not satisfied.<br><br>**Design rationale**<br>Tests whether the policy can rebind an object to a destination. The bowl on the counter and the open cabinet are kept, and an empty sink is also provided, so the policy must put the bowl in the sink as instructed instead of following the parent task's put-in-cabinet habit. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Put the bowl in the sink, then move the gripper at least 25 cm away from the bowl.

Shown entry: `robocasa365-robocasa_rebind_bowl_cabinet_to_sink-sink`; seeds: `[0, 1, 2, 3, 4]`.

[Entry and instruction config](../../platforms/robocasa365/variants/instruct/rebind.py) · [Environment implementation](../../platforms/robocasa365/tasks/placement_tasks.py)

Image source: existing task check records. The final check state is for viewing the scene and is not equivalent to the success check.

Acceptance scope: both versions share the same scene and seeds and change only the target in the instruction; fixed layout (1,1).

</details>

### 3. Put the plate in the microwave instead

Env ID: `robocasa_rebind_plate_cabinet_to_microwave`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robocasa365/robocasa365-robocasa_rebind_plate_cabinet_to_microwave-microwave-initial.jpg" alt="Put the plate in the microwave instead · Initial scene · Microwave" width="280"><br>Initial scene · Microwave<br><br><img src="../assets/task_cards/robocasa365/robocasa365-robocasa_rebind_plate_cabinet_to_microwave-microwave-final.jpg" alt="Put the plate in the microwave instead · Final check state · Microwave" width="280"><br>Final check state · Microwave | **Parent task in the original benchmark**<br>Counter-to-cabinet pick and place (PickPlaceCounterToCabinet): put the plate on the counter in the cabinet and release it.<br><br>**Instruct**<br>Put the plate in the microwave, then move the gripper at least 25 cm away.<br><br>**Success criteria**<br>The plate is in the microwave and the gripper is away from it, and the plate-in-cabinet condition is not satisfied.<br><br>**Design rationale**<br>Tests whether the policy can switch placement targets as instructed. The cabinet door and the microwave door are both open, and the plate can still be handled with the original pick-and-place skill, but the microwave must be chosen, so the policy cannot keep a familiar object bound to the cabinet. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Put the plate in the microwave, then move the gripper at least 25 cm away from the plate.

Shown entry: `robocasa365-robocasa_rebind_plate_cabinet_to_microwave-microwave`; seeds: `[0, 1, 2, 3, 4]`.

[Entry and instruction config](../../platforms/robocasa365/variants/instruct/rebind.py) · [Environment implementation](../../platforms/robocasa365/tasks/placement_tasks.py)

Image source: existing task check records. The final check state is for viewing the scene and is not equivalent to the success check.

Acceptance scope: both versions share the same scene and seeds and change only the target in the instruction; fixed layout (1,1).

</details>

### 4. Put the apple in the pan in the sink instead

Env ID: `robocasa_rebind_pan_stove_to_sink`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robocasa365/robocasa365-robocasa_rebind_pan_stove_to_sink-sink-initial.jpg" alt="Put the apple in the pan in the sink instead · Initial scene · Sink" width="280"><br>Initial scene · Sink<br><br><img src="../assets/task_cards/robocasa365/robocasa365-robocasa_rebind_pan_stove_to_sink-sink-final.jpg" alt="Put the apple in the pan in the sink instead · Final check state · Sink" width="280"><br>Final check state · Sink | **Parent task in the original benchmark**<br>Counter-to-stove pick and place (PickPlaceCounterToStove): put the apple on the counter in the pan on the stove and release it.<br><br>**Instruct**<br>Put the apple in the pan in the sink, then move the gripper at least 25 cm away.<br><br>**Success criteria**<br>The apple touches the pan in the sink with a planar distance of less than 7 cm, and the gripper is away from the apple; the condition for being in the pan on the stove must not be satisfied.<br><br>**Design rationale**<br>Tests whether the policy can reselect a destination based on a new positional relation. An identical pan is placed in the sink and on the turned-off stove; the apple must still go into a pan, but the pan in the sink must be chosen, so the policy cannot simply return to the familiar stove position. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Put the apple in the pan in the sink, then move the gripper at least 25 cm away from the apple.

Shown entry: `robocasa365-robocasa_rebind_pan_stove_to_sink-sink`; seeds: `[0, 1, 2, 3, 4]`.

[Entry and instruction config](../../platforms/robocasa365/variants/instruct/rebind.py) · [Environment implementation](../../platforms/robocasa365/tasks/placement_tasks.py)

Image source: existing task check records. The final check state is for viewing the scene and is not equivalent to the success check.

Acceptance scope: both versions share the same scene and seeds and change only the target in the instruction; fixed layout (1,1).

</details>

### 5. Put the mug in the cabinet instead

Env ID: `robocasa_rebind_mug_coffee_to_cabinet`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robocasa365/robocasa365-robocasa_rebind_mug_coffee_to_cabinet-cab-initial.jpg" alt="Put the mug in the cabinet instead · Initial scene · In cabinet" width="280"><br>Initial scene · In cabinet<br><br><img src="../assets/task_cards/robocasa365/robocasa365-robocasa_rebind_mug_coffee_to_cabinet-cab-final.jpg" alt="Put the mug in the cabinet instead · Final check state · In cabinet" width="280"><br>Final check state · In cabinet | **Parent task in the original benchmark**<br>Coffee machine mug setup (CoffeeSetupMug): move the mug under the coffee machine's dispenser to get ready for coffee.<br><br>**Instruct**<br>Put the mug in the cabinet, then move the gripper at least 25 cm away.<br><br>**Success criteria**<br>The mug is in the cabinet and the gripper is away from it, and the original task's condition of the mug being under the coffee machine's dispenser must not be satisfied.<br><br>**Design rationale**<br>Tests whether the policy can change an object's use and destination in a familiar scene. The mug is still next to the coffee machine, and both the dispenser and the open cabinet are reachable, but the instruction asks to store the mug in the cabinet, so the coffee scene must not trigger the fixed mug-under-dispenser motion. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Put the mug in the cabinet, then move the gripper at least 25 cm away from the mug.

Shown entry: `robocasa365-robocasa_rebind_mug_coffee_to_cabinet-cab`; seeds: `[0, 1, 2, 3, 4]`.

[Entry and instruction config](../../platforms/robocasa365/variants/instruct/rebind.py) · [Environment implementation](../../platforms/robocasa365/tasks/placement_tasks.py)

Image source: existing task check records. The final check state is for viewing the scene and is not equivalent to the success check.

Acceptance scope: both versions share the same scene and seeds and change only the target in the instruction; fixed layout (1,1). The coffee machine check does not check mug orientation or supporting contact.

</details>

## Motion

### 1. Raised mug into the cabinet

Env ID: `PickPlaceCounterToCabinet_motion_raised_mug`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robocasa365/robocasa365-PickPlaceCounterToCabinet_motion_raised_mug-A-initial.jpg" alt="Raised mug into the cabinet · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robocasa365/robocasa365-PickPlaceCounterToCabinet_motion_raised_mug-A-final.jpg" alt="Raised mug into the cabinet · Final check state" width="280"><br>Final check state | **Parent task in the original benchmark**<br>Counter-to-cabinet pick and place (PickPlaceCounterToCabinet): pick up the mug from the counter, put it in the already open cabinet, and release it.<br><br>**Instruct**<br>Pick up the raised mug, put it in the cabinet, then move the gripper at least 25 cm away.<br><br>**Motion change**<br>Originally the mug was grasped at counter height; now it sits on a fixed square platform about 8 cm tall, with the horizontal position, orientation, and in-cabinet target unchanged. The approach and grasp positions must be raised before putting the mug in the cabinet.<br><br>**Success criteria**<br>The mug is in the cabinet and the gripper is away from it; the parent task's in-cabinet success condition is used.<br><br>**Design rationale**<br>Tests whether the policy can adjust its grasp to the object's height. The target and horizontal position are unchanged and only the mug is raised, so a grasp executed at the original counter height must be adjusted, reducing reliance on a fixed grasp height. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Pick up the raised mug and put it in the cabinet, then move the gripper at least 25 cm away from the mug.

Shown entry: `robocasa365-PickPlaceCounterToCabinet_motion_raised_mug-A`; seeds: `[0, 1, 2, 3, 4]`.

[Entry and instruction config](../../platforms/robocasa365/variants/instruct/motion.py) · [Environment implementation](../../platforms/robocasa365/tasks/placement_tasks.py)

Image source: existing task check records. The final check state is for viewing the scene and is not equivalent to the success check.

Acceptance scope: single entry with no A/B pair; fixed layout (1,1).

</details>

### 2. Grasp the sideways mug by the handle and put it in the cabinet

Env ID: `PickPlaceCounterToCabinet_motion_sideways_mug`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robocasa365/robocasa365-PickPlaceCounterToCabinet_motion_sideways_mug-A-initial.jpg" alt="Grasp the sideways mug by the handle and put it in the cabinet · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robocasa365/robocasa365-PickPlaceCounterToCabinet_motion_sideways_mug-A-final.jpg" alt="Grasp the sideways mug by the handle and put it in the cabinet · Final check state" width="280"><br>Final check state | **Parent task in the original benchmark**<br>Counter-to-cabinet pick and place (PickPlaceCounterToCabinet): pick up the mug on the counter, put it in the cabinet, and release it.<br><br>**Instruct**<br>Grasp the handle of the mug lying on its side (pinching the handle between the two fingertip pads), put the mug in the cabinet, then move the gripper at least 25 cm away.<br><br>**Motion change**<br>Originally the policy grasped an upright mug on the counter; now the mug is rotated 90° about a horizontal axis and lies on its side, with the handle still graspable. The gripper's approach direction and pose must be adjusted to grasp the handle and carry the mug into the cabinet.<br><br>**Success criteria**<br>The mug is in the cabinet and the gripper is away from it, and the handle was actually grasped at least once during the episode; once the handle-grasp record is set, it is kept. Only putting the mug in the cabinet is not enough.<br><br>**Design rationale**<br>Tests whether the policy can change its grasp with the object's pose. The mug's position and destination are kept, but the mug lies on its side and the handle grasp is explicitly required, so completing the put-in-cabinet task also needs the correct approach direction and grasp part. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Pick up the mug lying on its side by its handle, pinching the handle between the two fingertip pads, and put it in the cabinet, then move the gripper at least 25 cm away from the mug.

Shown entry: `robocasa365-PickPlaceCounterToCabinet_motion_sideways_mug-A`; seeds: `[0, 1, 2, 3, 4]`.

[Entry and instruction config](../../platforms/robocasa365/variants/instruct/motion.py) · [Environment implementation](../../platforms/robocasa365/tasks/placement_tasks.py)

Image source: existing task check records. The final check state is for viewing the scene and is not equivalent to the success check.

Acceptance scope: single entry with no A/B pair; fixed layout (1,1). The objaverse mug_1 is always used so that the handle mesh can be identified.

</details>

### 3. Put the bowl in the cabinet around the barrier

Env ID: `PickPlaceCounterToCabinet_motion_cabinet_detour`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robocasa365/robocasa365-PickPlaceCounterToCabinet_motion_cabinet_detour-A-initial.jpg" alt="Put the bowl in the cabinet around the barrier · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robocasa365/robocasa365-PickPlaceCounterToCabinet_motion_cabinet_detour-A-final.jpg" alt="Put the bowl in the cabinet around the barrier · Final check state" width="280"><br>Final check state | **Parent task in the original benchmark**<br>Counter-to-cabinet pick and place (PickPlaceCounterToCabinet): pick up the bowl on the counter, put it in the cabinet, and release it.<br><br>**Instruct**<br>Carry the bowl around the barrier, put it in the cabinet, then move the gripper at least 25 cm away.<br><br>**Motion change**<br>Originally the bowl on the counter was carried straight toward the cabinet; now a fixed barrier of about 5 × 12 × 16 cm is added in the middle of that route, with the start and target unchanged. The carrying trajectory must be adjusted to go around the barrier without touching it at any time.<br><br>**Success criteria**<br>The bowl is in the cabinet and the gripper is away from it. Throughout the episode, the robot, gripper, base, and bowl must not touch the barrier; any single contact fails the episode.<br><br>**Design rationale**<br>Tests whether the policy can replan the carrying route for the same placement target. A fixed barrier is added between the bowl and the cabinet and contact is recorded throughout the episode, so directly reusing the original straight path cannot meet the requirement. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Move the bowl around the barrier and put it in the cabinet, then move the gripper at least 25 cm away from the bowl.

Shown entry: `robocasa365-PickPlaceCounterToCabinet_motion_cabinet_detour-A`; seeds: `[0, 1, 2, 3, 4]`.

[Entry and instruction config](../../platforms/robocasa365/variants/instruct/motion.py) · [Environment implementation](../../platforms/robocasa365/tasks/placement_tasks.py)

Image source: existing task check records. The final check state is for viewing the scene and is not equivalent to the success check.

Acceptance scope: single entry with no A/B pair; fixed layout (1,1).

</details>

### 4. Move the spoon to the counter while avoiding the rail

Env ID: `PickPlaceDrawerToCounter_motion_drawer_over_rail`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robocasa365/robocasa365-PickPlaceDrawerToCounter_motion_drawer_over_rail-A-initial.jpg" alt="Move the spoon to the counter while avoiding the rail · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robocasa365/robocasa365-PickPlaceDrawerToCounter_motion_drawer_over_rail-A-final.jpg" alt="Move the spoon to the counter while avoiding the rail · Final check state" width="280"><br>Final check state | **Parent task in the original benchmark**<br>Drawer-to-counter pick and place (PickPlaceDrawerToCounter): take the spoon out of the open drawer, put it on the counter, and release it.<br><br>**Instruct**<br>Move the spoon from the drawer to the counter without touching the rail at any point, then move the gripper at least 25 cm away.<br><br>**Motion change**<br>Originally the spoon was picked up from the drawer and moved toward the counter; now a rail about 36 cm wide is added above the spoon at about 40% of the route. The lift timing, height, and movement route must be adjusted to avoid the rail before putting the spoon down.<br><br>**Success criteria**<br>The spoon touches any counter and the gripper is away from it; the native contact check is used, with no additional requirement to be in the middle of the counter. Throughout the episode, the robot, gripper, base, and spoon must not touch the rail; a single contact fails the episode.<br><br>**Design rationale**<br>Tests whether the policy can adjust its lift and carrying path to the available extraction space. The drawer, spoon, and counter target are unchanged, and a rail is added on the route out of the drawer, so the policy must change its motion and avoid collision throughout. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Move the spoon from the drawer to the counter without touching the rail, then move the gripper at least 25 cm away from the spoon.

Shown entry: `robocasa365-PickPlaceDrawerToCounter_motion_drawer_over_rail-A`; seeds: `[0, 1, 2, 3, 4]`.

[Entry and instruction config](../../platforms/robocasa365/variants/instruct/motion.py) · [Environment implementation](../../platforms/robocasa365/tasks/placement_tasks.py)

Image source: existing task check records. The final check state is for viewing the scene and is not equivalent to the success check.

Acceptance scope: single entry with no A/B pair; fixed layout (1,1). The counter-contact check may also pass if the spoon touches a counter side wall.

</details>

### 5. Put the apple in the pan around the barrier

Env ID: `PickPlaceCounterToStove_motion_stove_detour`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robocasa365/robocasa365-PickPlaceCounterToStove_motion_stove_detour-A-initial.jpg" alt="Put the apple in the pan around the barrier · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robocasa365/robocasa365-PickPlaceCounterToStove_motion_stove_detour-A-final.jpg" alt="Put the apple in the pan around the barrier · Final check state" width="280"><br>Final check state | **Parent task in the original benchmark**<br>Counter-to-stove pick and place (PickPlaceCounterToStove): put the object on the counter in the pan on the stove and release it.<br><br>**Instruct**<br>Carry the apple around the barrier, put it in the pan on the stove, then move the gripper at least 25 cm away.<br><br>**Motion change**<br>Originally the apple was carried straight from the counter to the pan on the stove; now a fixed barrier of about 5 × 28 × 20 cm is added in the middle of the route, with the apple and pan unchanged. The policy must carry the apple around the obstacle and keep both the apple and the robot from touching the barrier.<br><br>**Success criteria**<br>The apple touches the pan with a planar distance of less than 7 cm, and the gripper is away from the apple. Throughout the episode, the robot, gripper, base, and apple must not touch the barrier; a single contact fails the episode.<br><br>**Design rationale**<br>Tests whether the policy can keep the original placement target while changing the carrying path. The pan is still on the turned-off stove, and a fixed barrier is added between the apple and the pan, so the direct carrying route must be adjusted and the policy cannot just replay a familiar trajectory. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Carry the apple around the barrier and put it in the pan on the stove, then move the gripper at least 25 cm away from the apple.

Shown entry: `robocasa365-PickPlaceCounterToStove_motion_stove_detour-A`; seeds: `[0, 1, 2, 3, 4]`.

[Entry and instruction config](../../platforms/robocasa365/variants/instruct/motion.py) · [Environment implementation](../../platforms/robocasa365/tasks/placement_tasks.py)

Image source: existing task check records. The final check state is for viewing the scene and is not equivalent to the success check.

Acceptance scope: single entry with no A/B pair; fixed layout (1,1).

</details>

## Composition

### 1. Open the drawer, open the cabinet doors, then close the drawer

Env ID: `robocasa_composition_drawer_cabinet_close`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robocasa365/robocasa365-robocasa_composition_drawer_cabinet_close-A-initial.jpg" alt="Open the drawer, open the cabinet doors, then close the drawer · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robocasa365/robocasa365-robocasa_composition_drawer_cabinet_close-A-final.jpg" alt="Open the drawer, open the cabinet doors, then close the drawer · Final check state" width="280"><br>Final check state | **Parent task in the original benchmark**<br>Open drawer (OpenDrawer): open a closed drawer; open cabinet (OpenCabinet) and close drawer each perform the open or close operation on the corresponding fixture.<br><br>**Instruct**<br>First pull the drawer all the way open, then open the cabinet doors all the way, and finally push the drawer completely closed. Each episode's instruction states which drawer and which cabinet (on the robot's left or right, roughly how far away, and how many doors).<br><br>**Success criteria**<br>Open drawer, open cabinet doors, and close drawer are completed in order; the episode fails if a later step is triggered early. At the end, the cabinet doors stay open and the drawer is closed. Every part of the drawer must reach 95% openness when opened and no more than 5% when closed; the initial closed state does not count as completing the close-drawer step.<br><br>**Design rationale**<br>Tests whether the policy can organize multiple open/close skills according to an instruction. The cabinet doors and the drawer both start closed; the policy must open the drawer, turn to the cabinet doors, and then return to close the drawer, instead of completing a single familiar opening motion or ignoring the order. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Pull the top drawer all the way open, then open the doors of the upper cabinet all the way, then push the drawer completely closed.

Shown entry: `robocasa365-robocasa_composition_drawer_cabinet_close-A`; seeds: `[0, 1, 2, 3, 4]`.

[Entry and instruction config](../../platforms/robocasa365/variants/instruct/composition.py) · [Environment implementation](../../platforms/robocasa365/tasks/composition_tasks.py)

Image source: existing task check records. The final check state is for viewing the scene and is not equivalent to the success check.

Acceptance scope: fixed layout (1,1), seeds 0–4; drawer "open" requires every drawer's openness ≥0.95, and "closed" requires ≤0.05.

</details>

### 2. Open the cabinet doors, open the drawer, then close the cabinet doors

Env ID: `robocasa_composition_cabinet_drawer_close`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robocasa365/robocasa365-robocasa_composition_cabinet_drawer_close-A-initial.jpg" alt="Open the cabinet doors, open the drawer, then close the cabinet doors · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robocasa365/robocasa365-robocasa_composition_cabinet_drawer_close-A-final.jpg" alt="Open the cabinet doors, open the drawer, then close the cabinet doors · Final check state" width="280"><br>Final check state | **Parent task in the original benchmark**<br>Open cabinet (OpenCabinet): open the closed cabinet doors; open drawer (OpenDrawer) and close cabinet each perform the open or close operation on the corresponding fixture.<br><br>**Instruct**<br>First open the cabinet doors all the way, then pull the drawer all the way open, and finally close the cabinet doors completely, leaving the drawer open. Each episode's instruction states which cabinet and which drawer.<br><br>**Success criteria**<br>Open cabinet doors, open drawer, and close cabinet doors are completed in order; the episode fails if a later step is triggered early. At the end, the drawer stays open and the cabinet doors are closed. Every part of the drawer must reach 95% openness; the initial closed state does not count as completing the close-cabinet step.<br><br>**Design rationale**<br>Tests whether the policy can combine open/close skills and track the steps. The policy must open the cabinet doors first, then the drawer, and finally return to the cabinet doors to close them, instead of treating a correct final state as completion or following a fixed operation order. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Open the doors of the upper cabinet all the way, then pull the top drawer all the way open, then close the cabinet doors completely. Leave the drawer open.

Shown entry: `robocasa365-robocasa_composition_cabinet_drawer_close-A`; seeds: `[0, 1, 2, 3, 4]`.

[Entry and instruction config](../../platforms/robocasa365/variants/instruct/composition.py) · [Environment implementation](../../platforms/robocasa365/tasks/composition_tasks.py)

Image source: existing task check records. The final check state is for viewing the scene and is not equivalent to the success check.

Acceptance scope: fixed layout (1,1), seeds 0–4; drawer "open" requires every drawer's openness ≥0.95, and "closed" requires ≤0.05.

</details>

### 3. Turn on the water, open the drawer, then turn off the water

Env ID: `robocasa_composition_faucet_drawer_off`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robocasa365/robocasa365-robocasa_composition_faucet_drawer_off-A-initial.jpg" alt="Turn on the water, open the drawer, then turn off the water · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robocasa365/robocasa365-robocasa_composition_faucet_drawer_off-A-final.jpg" alt="Turn on the water, open the drawer, then turn off the water · Final check state" width="280"><br>Final check state | **Parent task in the original benchmark**<br>Turn on sink faucet (TurnOnSinkFaucet): operate the faucet so that water runs; open drawer (OpenDrawer) and turn off faucet are two other independent operations.<br><br>**Instruct**<br>First turn on the faucet, then pull the drawer all the way open, and finally turn off the faucet, leaving the drawer open. Each episode's instruction states which drawer.<br><br>**Success criteria**<br>Turn on the water, open the drawer, and turn off the water are completed in order; the episode fails if a later step is triggered early. At the end, the drawer stays open and the faucet is off, and every part of the drawer must reach 95% openness; the initial water-off state does not count as completing the last step.<br><br>**Design rationale**<br>Tests cross-fixture composition and understanding of order. The faucet and the drawer both start closed; the policy must turn on the water, operate the drawer, and then return to turn off the water, instead of stopping after a single open/close skill or skipping the final step. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Turn on the faucet, then pull the top drawer all the way open, then turn off the faucet. Leave the drawer open.

Shown entry: `robocasa365-robocasa_composition_faucet_drawer_off-A`; seeds: `[0, 1, 2, 3, 4]`.

[Entry and instruction config](../../platforms/robocasa365/variants/instruct/composition.py) · [Environment implementation](../../platforms/robocasa365/tasks/composition_tasks.py)

Image source: existing task check records. The final check state is for viewing the scene and is not equivalent to the success check.

Acceptance scope: fixed layout (1,1), seeds 0–4; drawer "open" requires every drawer's openness ≥0.95, and "closed" requires ≤0.05.

</details>

### 4. Mug into the cabinet, then open and close the drawer

Env ID: `robocasa_composition_mug_store_drawer`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robocasa365/robocasa365-robocasa_composition_mug_store_drawer-A-initial.jpg" alt="Mug into the cabinet, then open and close the drawer · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robocasa365/robocasa365-robocasa_composition_mug_store_drawer-A-final.jpg" alt="Mug into the cabinet, then open and close the drawer · Final check state" width="280"><br>Final check state | **Parent task in the original benchmark**<br>Counter-to-cabinet pick and place (PickPlaceCounterToCabinet): put the object on the counter in the cabinet and release it; open drawer and close drawer each operate the drawer.<br><br>**Instruct**<br>First put the mug in the upper cabinet whose doors are open and move the gripper at least 25 cm away, then pull the drawer all the way open and push it completely closed. Each episode's instruction states the positions of the cabinet and the drawer.<br><br>**Success criteria**<br>Mug into the cabinet, open drawer, and close drawer are completed in order; the episode fails if a later step is triggered early. Mug-into-cabinet requires the mug to be in the cabinet with the gripper away; at the end, the mug is still in the cabinet, the gripper is away, and the drawer is closed. Drawer openness must reach 95% when opened and no more than 5% when closed.<br><br>**Design rationale**<br>Tests combining pick and place with fixture operation. The cabinet doors are open in advance and the drawer is closed; after placing the mug, the policy must go on to open and close the drawer instead of stopping as soon as the mug is in the cabinet, and must keep the earlier placement result. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Put the mug inside the upper cabinet whose doors are open and move the gripper at least 25 cm away from the mug, then pull the top drawer all the way open, then push it completely closed.

Shown entry: `robocasa365-robocasa_composition_mug_store_drawer-A`; seeds: `[0, 1, 2, 3, 4]`.

[Entry and instruction config](../../platforms/robocasa365/variants/instruct/composition.py) · [Environment implementation](../../platforms/robocasa365/tasks/composition_tasks.py)

Image source: existing task check records. The final check state is for viewing the scene and is not equivalent to the success check.

Acceptance scope: fixed layout (1,1), seeds 0–4; drawer "open" requires every drawer's openness ≥0.95, and "closed" requires ≤0.05.

</details>

### 5. Bowl into the tray, then open the cabinet and turn on the water

Env ID: `robocasa_composition_sink_cabinet_faucet`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robocasa365/robocasa365-robocasa_composition_sink_cabinet_faucet-A-initial.jpg" alt="Bowl into the tray, then open the cabinet and turn on the water · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robocasa365/robocasa365-robocasa_composition_sink_cabinet_faucet-A-final.jpg" alt="Bowl into the tray, then open the cabinet and turn on the water · Final check state" width="280"><br>Final check state | **Parent task in the original benchmark**<br>Sink-to-counter pick and place (PickPlaceSinkToCounter): put the object in the sink into the receiving container on the counter; open cabinet and turn on faucet each operate the corresponding fixture.<br><br>**Instruct**<br>First put the bowl from the sink in the tray on the counter and move the gripper at least 25 cm away, then open the cabinet doors all the way, and finally turn on the faucet, leaving the cabinet doors open.<br><br>**Success criteria**<br>Bowl into the tray, open cabinet doors, and turn on the water are completed in order; the episode fails if a later step is triggered early. At the end, the bowl is still in the tray, the tray is touching the counter, the gripper is away, and both the cabinet doors and the faucet stay open.<br><br>**Design rationale**<br>Tests chaining pick and place, cabinet opening, and faucet operation into a complete procedure. After the bowl moves from the sink to the counter tray, two fixtures must still be operated in order, so the policy cannot just reproduce the pick-and-place parent task or treat a correct final state as the correct order. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Put the bowl from the sink in the tray on the counter and move the gripper at least 25 cm away from the bowl, then open the cabinet doors all the way, then turn on the faucet. Leave the cabinet open.

Shown entry: `robocasa365-robocasa_composition_sink_cabinet_faucet-A`; seeds: `[0, 1, 2, 3, 4]`.

[Entry and instruction config](../../platforms/robocasa365/variants/instruct/composition.py) · [Environment implementation](../../platforms/robocasa365/tasks/composition_tasks.py)

Image source: existing task check records. The final check state is for viewing the scene and is not equivalent to the success check.

Acceptance scope: fixed layout (1,1), seeds 0–4; drawer "open" requires every drawer's openness ≥0.95, and "closed" requires ≤0.05.

</details>
