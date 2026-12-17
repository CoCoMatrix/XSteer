# RoboDojo Instruct Task Cards

[Back to platform index](README.md) · [RoboDojo platform notes](../../platforms/robodojo/README.md)

This page covers **27 confirmed task environments**, corresponding to **44 Instruct entries** in the original suite. Each card shows only one representative instruction (where A/B variants exist, the one selected for this card); the full A/B data remains in the [dev suite](../../suites/robodojo/dev.json).

The folded section of each card keeps the exact English instruction, the entry ID, and the implementation links. Motion cards also describe the parent task's motion, the scene changes, and the motion that must be adapted.

Images are stored in the repository alongside the documents and can be viewed directly in GitHub's Markdown preview. Images labeled "Target state (state-constructed)" illustrate the scene and the success check; the Motion "Final scene" images come from historical validation of physical reference motions.


| Category | Task cards | Original entries |
|---|---:|---:|
| [Semantic](#semantic) | 5 | 10 |
| [Spatial](#spatial) | 5 | 10 |
| [Rebind](#rebind) | 6 | 12 |
| [Motion](#motion) | 8 | 9 |
| [Composition](#composition) | 3 | 3 |
| **Total** | **27** | **44** |

## Semantic

### 1. Sort by purpose in a specified order

Env ID: `classify_objects_semantic`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robodojo/robodojo-semantic-classify-objects-a-initial.jpg" alt="Sort by purpose in a specified order · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robodojo/robodojo-semantic-classify-objects-a-final.jpg" alt="Sort by purpose in a specified order · Target state (state-constructed)" width="280"><br>Target state (state-constructed) | **Original benchmark parent task**<br>The original task sorts pens, cameras, and toy cars into three baskets by category, with each category in its own basket, then returns both arms to their initial poses (classify_objects).<br><br>**Instruct**<br>Sort the objects into baskets in the order "objects used for writing → objects used to take photographs → miniature road vehicles." Use a separate basket for each category and keep that choice once made; place and release every object of the current category before moving on to the next. Finally, open both grippers and return both arms to their initial poses.<br><br>**Success criteria**<br>Each category occupies its own basket and may not switch baskets once chosen; objects of the next category may enter a basket only after every object of the current category has been placed stably and released. Placing a later category early is a failure; at the end, everything must be sorted correctly, the grippers open, and both arms back in their initial poses.<br><br>**Design rationale**<br>Tests whether object categories can be inferred from "writing, photographing, road vehicles" and whether the ordering is understood. Purpose descriptions replace object names and the sorting order is specified, so actions must be organized according to the new instruction, reducing reliance on familiar wording and fixed procedures. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Sort all objects by category into the three baskets, using a separate basket for each category. First sort the objects used for writing, then the objects used to take photographs, and finally the miniature road vehicles. Finish placing and releasing every object of the current category before placing any object from a later category into a basket. You may choose which basket to use for each category, but keep that assignment consistent. Finally, fully open both grippers and return both arms to their initial poses.

Shown entry: `robodojo-semantic-classify-objects-a`; seeds: `[0, 1]`.

[Environment implementation](../../platforms/robodojo/tasks/classify_objects_semantic.py) · [Task notes](../../platforms/robodojo/tasks/docs/classify_objects_semantic/README.md) · [Validation record](../../platforms/robodojo/tasks/docs/classify_objects_semantic/VALIDATION.md)

Image source: historical review screenshots; the target state was produced by setting object states directly and running the simulation. It illustrates the scene and the success check and does not represent a robot completion trajectory.

Validation scope: the pilot layouts are official set 0 files 3 and 4, not held-out. The solve is a state fixture (objects placed directly, then physics run); it only shows that the check is satisfiable and that A/B are distinguishable, and is not a robot policy.

</details>

### 2. Insert pens in an order set by their purpose

Env ID: `fill_pen_holder_semantic`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robodojo/robodojo-semantic-fill-pen-holder-a-initial.jpg" alt="Insert pens in an order set by their purpose · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robodojo/robodojo-semantic-fill-pen-holder-a-final.jpg" alt="Insert pens in an order set by their purpose · Target state (state-constructed)" width="280"><br>Target state (state-constructed) | **Original benchmark parent task**<br>The original task holds the pen holder with one hand, inserts four pens one at a time with the other hand, then puts the filled holder back on the table (fill_pen_holder).<br><br>**Instruct**<br>Keep holding the upright pen holder with one hand; with the other hand, first insert the pens used for ordinary writing one at a time, then the pens used to highlight text. Insert and release every pen of one type before switching types. Pens with exposed tips go tip down; capped pens go cap up, plain tail down. Once all pens are in, put the holder back upright, release it, and return both arms to their initial poses.<br><br>**Success criteria**<br>The upright pen holder is held stably before the first pen is inserted, and the same hand keeps holding it while pens are inserted; pens are inserted and released one at a time in type order. At the end, all four pens have the correct orientation, the holder is put back upright and released, the grippers are open, and both arms are back in their initial poses.<br><br>**Design rationale**<br>Tests whether "ordinary writing" and "highlighting text" are understood to refer to two types of pens. The hold-the-holder and insert-pens motions are kept, and purpose descriptions require writing pens first and highlighters second, so the semantics must be mapped to specific objects and order. |

<details>
<summary>Exact English instruction and implementation record</summary>

> First pick up the pen holder with one hand and keep holding it upright. With the other hand, insert the pens used for ordinary writing first, then the pens used to highlight passages of text, one pen at a time. Finish inserting and releasing every pen of the first type before inserting any pen of the second type. The order within each type is up to you. Put exposed writing tips downward; for capped pens and highlighters, keep the capped writing end upward and insert the plain barrel tail downward. Keep holding the holder until all four pens rest inside it. Finally put the filled holder upright on the table, release it, fully open both grippers, and return both arms to their initial poses.

Shown entry: `robodojo-semantic-fill-pen-holder-a`; seeds: `[0, 1]`.

[Environment implementation](../../platforms/robodojo/tasks/fill_pen_holder_semantic.py) · [Task notes](../../platforms/robodojo/tasks/docs/fill_pen_holder_semantic/README.md) · [Validation record](../../platforms/robodojo/tasks/docs/fill_pen_holder_semantic/VALIDATION.md)

Image source: historical review screenshots; the target state was produced by setting object states directly and running the simulation. It illustrates the scene and the success check and does not represent a robot completion trajectory.

Validation scope: holding the holder and releasing are both geometric proxies, not contact sensing. The solve is a state fixture (objects placed directly, then physics run); it only shows that the check is satisfiable and that A/B are distinguishable, and is not a robot policy.

</details>

### 3. Hang mugs in an order set by appearance

Env ID: `hang_mugs_semantic`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robodojo/robodojo-semantic-hang-mugs-a-initial.jpg" alt="Hang mugs in an order set by appearance · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robodojo/robodojo-semantic-hang-mugs-a-final.jpg" alt="Hang mugs in an order set by appearance · Target state (state-constructed)" width="280"><br>Target state (state-constructed) | **Original benchmark parent task**<br>The original task hangs three mugs from the table on the mug rack by their handles, leaves the mugs on the rack, and returns both arms to their starting poses (hang_mugs).<br><br>**Instruct**<br>Hang the mugs in the order "pink pumpkin-shaped mug → plain brown mug → the mug that is neither pink nor brown." Release each mug and let it hang securely before hanging the next, then return both arms to their starting poses.<br><br>**Success criteria**<br>Each mug must meet the hanging position condition, with both hands off it and its handle hanging securely; the next mug may be hung only after the previous one hangs securely, and an out-of-order hang cannot be fixed by re-hanging. At the end, all three mugs are still hanging securely and both arms are back in their starting poses.<br><br>**Design rationale**<br>Tests compositional reference using color, shape, and "neither pink nor brown." A pink pumpkin mug is introduced and the hanging order is specified by appearance, so the specific mugs must be identified before acting, reducing reliance on the original mug appearances and fixed procedure. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Hang the pink pumpkin-shaped mug first, then the plain brown mug, and finally the mug that is neither pink nor brown. Release each mug and let it hang securely on the rack before hanging the next. Return both arms to their starting poses.

Shown entry: `robodojo-semantic-hang-mugs-a`; seeds: `[0, 1]`.

[Environment implementation](../../platforms/robodojo/tasks/hang_mugs_semantic.py) · [Task notes](../../platforms/robodojo/tasks/docs/hang_mugs_semantic/README.md) · [Validation record](../../platforms/robodojo/tasks/docs/hang_mugs_semantic/VALIDATION.md)

Image source: historical review screenshots; the target state was produced by setting object states directly and running the simulation. It illustrates the scene and the success check and does not represent a robot completion trajectory.

Validation scope: the check does not verify the handle-through-hook topology. The solve is a physics state fixture, not a robot policy.

</details>

### 4. Organize the table by functional descriptions and order

Env ID: `organize_table_semantic`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robodojo/robodojo-semantic-organize-table-a-initial.jpg" alt="Organize the table by functional descriptions and order · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robodojo/robodojo-semantic-organize-table-a-final.jpg" alt="Organize the table by functional descriptions and order · Target state (state-constructed)" width="280"><br>Target state (state-constructed) | **Original benchmark parent task**<br>The original task puts the alarm clock on top of the drawer cabinet, the figurine at the center of the square stand, the mouse on the mouse pad, and the keyboard inside its outline frame, aligning each item (organize_table).<br><br>**Instruct**<br>First place "the device that tells the time and wakes you up" upright on top of the drawer cabinet, then place "the decorative figurine" upright at the center of the gray square stand; next place "the handheld device used to move the on-screen pointer" on the mouse pad, pointing toward the screen; finally place "the device with keys used to type text" keys up inside its outline frame, aligned with the screen. Release each item and let it come to rest before placing the next, then open the grippers and return both arms to their initial poses.<br><br>**Success criteria**<br>The four items must be released in the specified order and come to rest at their targets, and each item may be placed only after the previous one is complete; out-of-order or simultaneous placement fails. Final positions, orientations, and support must all be correct, with the grippers open and both arms back in their initial poses.<br><br>**Design rationale**<br>Tests whether objects can be identified from purpose descriptions and whether their target locations and ordering are understood. Object names are replaced with functional descriptions such as "tells the time and wakes you up" and "moves the pointer," so the new wording must be mapped to specific objects, reducing reliance on familiar names. |

<details>
<summary>Exact English instruction and implementation record</summary>

> First, place the device that tells the time and wakes you up upright on top of the drawer cabinet. Next, place the decorative figurine upright at the center of the gray square stand. Then, place the handheld device used to move the on-screen pointer on its mouse pad, pointing toward the screen. Finally, place the device with keys used to type text flat over its marked frame, with its keys facing up and aligned with the screen. Release each item and let it rest in its target location before placing the next. Leave all four items in place, fully open both grippers, and return both arms to their initial poses.

Shown entry: `robodojo-semantic-organize-table-a`; seeds: `[0, 1]`.

[Environment implementation](../../platforms/robodojo/tasks/organize_table_semantic.py) · [Task notes](../../platforms/robodojo/tasks/docs/organize_table_semantic/README.md) · [Validation record](../../platforms/robodojo/tasks/docs/organize_table_semantic/VALIDATION.md)

Image source: historical review screenshots; the target state was produced by setting object states directly and running the simulation. It illustrates the scene and the success check and does not represent a robot completion trajectory.

Validation scope: in seed 1 the alarm clock is shifted 12 cm left so that the keyboard can be placed first. The solve is a physics state fixture, not a robot policy.

</details>

### 5. Select the coin to deposit by color

Env ID: `deposit_coin_semantic`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robodojo/robodojo-semantic-deposit-coin-a-initial.jpg" alt="Select the coin to deposit by color · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robodojo/robodojo-semantic-deposit-coin-a-final.jpg" alt="Select the coin to deposit by color · Target state (state-constructed)" width="280"><br>Target state (state-constructed) | **Original benchmark parent task**<br>The original task takes a coin from its holder, deposits it into the coin bank through the slot on top, releases it, and returns both arms to their starting poses (deposit_coin).<br><br>**Instruct**<br>Take only the gold coin and deposit it completely into the coin bank through the slot; leave the silver coin in its original holder. Release the deposited coin, open both grippers, and return both arms to their starting poses.<br><br>**Success criteria**<br>The gold coin is fully inside the bank and at rest; the silver coin is not in the bank and stays roughly in its original position and orientation. At the end the grippers are open and both arms are back in their starting poses; the current check does not track whether the coin passes through the slot the whole way.<br><br>**Design rationale**<br>Tests whether the color reference "gold" is understood and only the target object is manipulated. A silver distractor coin that differs only in color is added, and the gold and silver positions are swapped between the two layouts so the target color cannot be memorized as a fixed position. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Take only the gold-colored coin from its holder and deposit it completely through the slot into the coin bank. Leave the silver-colored coin in its original holder. Release the deposited coin, fully open both grippers, and return both arms to their initial poses.

Shown entry: `robodojo-semantic-deposit-coin-a`; seeds: `[0, 1]`.

[Environment implementation](../../platforms/robodojo/tasks/deposit_coin_semantic.py) · [Task notes](../../platforms/robodojo/tasks/docs/deposit_coin_semantic/README.md) · [Validation record](../../platforms/robodojo/tasks/docs/deposit_coin_semantic/VALIDATION.md)

Image source: historical review screenshots; the target state was produced by setting object states directly and running the simulation. It illustrates the scene and the success check and does not represent a robot completion trajectory.

Validation scope: the solve places the target coin above the slot and lets it fall in on its own; it is a physics fixture, not a robot policy.

</details>

## Spatial

### 1. Insert pens from left to right

Env ID: `fill_pen_holder_spatial`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robodojo/robodojo-spatial-fill-pen-holder-a-initial.jpg" alt="Insert pens from left to right · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robodojo/robodojo-spatial-fill-pen-holder-a-final.jpg" alt="Insert pens from left to right · Target state (state-constructed)" width="280"><br>Target state (state-constructed) | **Original benchmark parent task**<br>The original task holds the pen holder with one hand, inserts four pens one at a time with the other hand, then puts the filled holder back on the table (fill_pen_holder).<br><br>**Instruct**<br>Hold the pen holder with one hand; with the other hand, starting from the leftmost pen, insert the pens one at a time from left to right, then put the holder back down. Left and right are from the robot's head-camera view and are judged by initial positions.<br><br>**Success criteria**<br>The original task's insertion condition is met, and the order of each pen's first valid insertion follows the initial left-to-right positions. The original check is reused; holding the holder with one hand throughout is not additionally verified.<br><br>**Design rationale**<br>Tests whether "leftmost" and "left to right" can be mapped to the current layout and used to order the actions. The insertion order is set by initial spatial position, so each pen's position must be re-identified, reducing reliance on a fixed object order. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Hold the pen holder with one hand and place all pens into it with the other hand, one pen at a time, starting with the leftmost pen and moving toward the right. Then put the holder back down.

Shown entry: `robodojo-spatial-fill-pen-holder-a`; seeds: `[0, 1]`.

[Environment implementation](../../platforms/robodojo/tasks/fill_pen_holder_spatial.py) · [Task notes](../../platforms/robodojo/tasks/docs/fill_pen_holder_spatial/README.md) · [Validation record](../../platforms/robodojo/tasks/docs/fill_pen_holder_spatial/VALIDATION.md)

Image source: historical review screenshots; the target state was produced by setting object states directly and running the simulation. It illustrates the scene and the success check and does not represent a robot completion trajectory.

Validation scope: "left" is the left of the robot's head-camera view (world -x); official eval set 0 files 0 and 1, not held-out. The solve is a state fixture (objects placed directly, then physics run); it only shows that the check is satisfiable and that A/B are distinguishable, and is not a robot policy. The minimum x spacing between pens is about 3.8 cm.

</details>

### 2. Stack bowls with the leftmost bowl as the base

Env ID: `stack_bowls_spatial`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robodojo/robodojo-spatial-stack-bowls-a-initial.jpg" alt="Stack bowls with the leftmost bowl as the base · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robodojo/robodojo-spatial-stack-bowls-a-final.jpg" alt="Stack bowls with the leftmost bowl as the base · Target state (state-constructed)" width="280"><br>Target state (state-constructed) | **Original benchmark parent task**<br>The original task nests the three bowls on the table upright, with the bottom bowl flat on the table, then returns both arms to their initial poses (stack_bowls).<br><br>**Instruct**<br>Use the initially leftmost bowl as the base and leave it on the table; nest the middle bowl into it, then nest the rightmost bowl on top. Left and right are from the robot's head-camera view.<br><br>**Success criteria**<br>The three bowls are nested upright with the bottom bowl flat on the table, and from bottom to top they are the initially leftmost, middle, and rightmost bowls; both arms are back in their initial poses. The current check verifies the final stacking relation and does not separately record the order in which bowls were placed.<br><br>**Design rationale**<br>Tests whether left/right position can be used to select the base bowl and form the specified stacking relation. Based on initial positions, the left bowl is the base, the middle bowl goes in the middle, and the right bowl goes on top, so the spatial reference must be converted into a vertical relation, reducing reliance on a fixed stacking order. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Stack the three bowls together, starting from the leftmost bowl: leave it on the table as the base, nest the middle bowl into it, and then nest the rightmost bowl on top.

Shown entry: `robodojo-spatial-stack-bowls-a`; seeds: `[0, 1]`.

[Environment implementation](../../platforms/robodojo/tasks/stack_bowls_spatial.py) · [Task notes](../../platforms/robodojo/tasks/docs/stack_bowls_spatial/README.md) · [Validation record](../../platforms/robodojo/tasks/docs/stack_bowls_spatial/VALIDATION.md)

Image source: historical review screenshots; the target state was produced by setting object states directly and running the simulation. It illustrates the scene and the success check and does not represent a robot completion trajectory.

Validation scope: "left" is the left of the robot's head-camera view (world -x); official eval set 0 files 0 and 1, not held-out. The solve is a state fixture (objects placed directly, then physics run); it only shows that the check is satisfiable and that A/B are distinguishable, and is not a robot policy.

</details>

### 3. Throw bottles into the dustbin from left to right

Env ID: `put_bottles_into_dustbin_spatial`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robodojo/robodojo-spatial-put-bottles-into-dustbin-a-initial.jpg" alt="Throw bottles into the dustbin from left to right · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robodojo/robodojo-spatial-put-bottles-into-dustbin-a-final.jpg" alt="Throw bottles into the dustbin from left to right · Target state (state-constructed)" width="280"><br>Target state (state-constructed) | **Original benchmark parent task**<br>The original task throws the four bottles on the table into the dustbin one at a time, using a two-hand handover when needed, then returns both arms to their starting poses (put_bottles_into_dustbin).<br><br>**Instruct**<br>Starting from the leftmost bottle, pick up the bottles one at a time from left to right and throw them into the dustbin, using a two-hand handover when needed. Left and right are from the robot's head-camera view and are judged by initial positions.<br><br>**Success criteria**<br>All four bottles land in the bottom region of the dustbin and both arms are back in their starting poses; the order of each bottle's first valid entry into the bin must follow the initial left-to-right positions, so having all bottles in the bin at the end is not sufficient to pass.<br><br>**Design rationale**<br>Tests whether "starting from the leftmost" can be turned into a continuous sequence of actions. The bin order is set by initial left/right position, so the bottles' positions in the current scene must be identified first, reducing reliance on a fixed picking route. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Pick up the bottles and throw them into the dustbin one at a time, starting with the leftmost bottle and moving toward the right, using handover when needed.

Shown entry: `robodojo-spatial-put-bottles-into-dustbin-a`; seeds: `[0, 1]`.

[Environment implementation](../../platforms/robodojo/tasks/put_bottles_into_dustbin_spatial.py) · [Task notes](../../platforms/robodojo/tasks/docs/put_bottles_into_dustbin_spatial/README.md) · [Validation record](../../platforms/robodojo/tasks/docs/put_bottles_into_dustbin_spatial/VALIDATION.md)

Image source: historical review screenshots; the target state was produced by setting object states directly and running the simulation. It illustrates the scene and the success check and does not represent a robot completion trajectory.

Validation scope: "left" is the left of the robot's head-camera view (world -x); official eval set 0 files 0 and 1, not held-out. The solve is a state fixture (objects placed directly, then physics run); it only shows that the check is satisfiable and that A/B are distinguishable, and is not a robot policy.

</details>

### 4. Move the left T-shaped block first, then swap

Env ID: `swap_T_spatial`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robodojo/robodojo-spatial-swap-T-a-initial.jpg" alt="Move the left T-shaped block first, then swap · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robodojo/robodojo-spatial-swap-T-a-final.jpg" alt="Move the left T-shaped block first, then swap · Target state (state-constructed)" width="280"><br>Target state (state-constructed) | **Original benchmark parent task**<br>The original task picks up two T-shaped blocks, swaps each into the other's original position and orientation, then returns both arms to their starting poses (swap_T).<br><br>**Instruct**<br>First move the T-shaped block initially on the left, then move the other block, swapping each into the other's original position and orientation. Left and right are from the robot's head-camera view.<br><br>**Success criteria**<br>Each block reaches the other's original position and matches its original orientation, and both arms are back in their starting poses; the block initially on the left must first move more than 2 cm away from its original position in the tabletop plane, and the other block moves afterward; moving both away simultaneously does not pass.<br><br>**Design rationale**<br>Tests whether the spatial reference "left" is understood and used to decide the first step of the swap. The position-swap goal is kept and moving the left block first is additionally specified; reaching the correct final state alone does not satisfy the ordering requirement. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Pick up the two T-shaped blocks, swap their positions, and place them back with the correct orientations. Move the left T-shaped block first.

Shown entry: `robodojo-spatial-swap-T-a`; seeds: `[0, 1]`.

[Environment implementation](../../platforms/robodojo/tasks/swap_T_spatial.py) · [Task notes](../../platforms/robodojo/tasks/docs/swap_T_spatial/README.md) · [Validation record](../../platforms/robodojo/tasks/docs/swap_T_spatial/VALIDATION.md)

Image source: historical review screenshots; the target state was produced by setting object states directly and running the simulation. It illustrates the scene and the success check and does not represent a robot completion trajectory.

Validation scope: "left" is the left of the robot's head-camera view (world -x); official eval set 0 files 0 and 1, not held-out. The solve is a state fixture (objects placed directly, then physics run); it only shows that the check is satisfiable and that A/B are distinguishable, and is not a robot policy.

</details>

### 5. Toast the two leftmost slices of bread

Env ID: `make_toast_spatial`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robodojo/robodojo-spatial-make-toast-a-initial.jpg" alt="Toast the two leftmost slices of bread · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robodojo/robodojo-spatial-make-toast-a-final.jpg" alt="Toast the two leftmost slices of bread · Target state (state-constructed)" width="280"><br>Target state (state-constructed) | **Original benchmark parent task**<br>The original task takes two slices of bread from the bread shelf, puts one into each of the toaster's two slots, presses the lever down, then returns both arms to their initial poses (make_toast).<br><br>**Instruct**<br>Take the two slices initially at the left end of the bread shelf, put one into each toaster slot, then press the lever down. Left and right are from the robot's head-camera view.<br><br>**Success criteria**<br>Each of the toaster's two slots holds one upright slice at the correct position and depth, the lever is pressed down, two slices remain on the shelf, and both arms are back in their initial poses; the slots must hold exactly the two slices initially at the left end, in either order.<br><br>**Design rationale**<br>Tests whether the correct target set can be selected from "the two at the left end." The toasting motion is kept and the objects to take are restricted by initial spatial position, so bread must be chosen from the current layout, reducing reliance on fixed object identities. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Pick up the two slices of bread at the left end of the bread shelf, place them into the toaster, and press the lever down.

Shown entry: `robodojo-spatial-make-toast-a`; seeds: `[0, 1]`.

[Environment implementation](../../platforms/robodojo/tasks/make_toast_spatial.py) · [Task notes](../../platforms/robodojo/tasks/docs/make_toast_spatial/README.md) · [Validation record](../../platforms/robodojo/tasks/docs/make_toast_spatial/VALIDATION.md)

Image source: historical review screenshots; the target state was produced by setting object states directly and running the simulation. It illustrates the scene and the success check and does not represent a robot completion trajectory.

Validation scope: "left" is the left of the robot's head-camera view (world -x); official eval set 0 files 0 and 1, not held-out. The solve is a state fixture (objects placed directly, then physics run); it only shows that the check is satisfiable and that A/B are distinguishable, and is not a robot policy.

</details>

## Rebind

### 1. Uncover blocks in a new order

Env ID: `cover_blocks_rebind`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robodojo/robodojo-rebind-cover-blocks-a-initial.jpg" alt="Uncover blocks in a new order · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robodojo/robodojo-rebind-cover-blocks-a-final.jpg" alt="Uncover blocks in a new order · Target state (state-constructed)" width="280"><br>Target state (state-constructed) | **Original benchmark parent task**<br>Cover blocks (cover_blocks): cover three blocks with cups from left to right, remember their colors, then uncover them in the order red → green → blue, without moving the blocks.<br><br>**Instruct**<br>Cover the blocks from left to right, remember their colors, then uncover them in the order green → blue → red.<br><br>**Success criteria**<br>All blocks are first covered from left to right, then uncovered one by one in the order green → blue → red, judged by the order of first completion. At the end all three blocks are exposed, the cups are mouth down, no block has moved more than 5 cm horizontally at any time, and both arms are back in their initial poses; re-covering cannot fix an incorrect order.<br><br>**Design rationale**<br>Tests whether colors can be rebound to a new uncovering order according to the instruction. The original objects and the cup-covering procedure are kept and the uncovering order is changed to green → blue → red, so the red → green → blue order from training cannot simply be reproduced. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Cover the blocks from left to right, remember their colors, then uncover them in the order: green, blue, and red.

Shown entry: `robodojo-rebind-cover-blocks-a`; seeds: `[0, 1]`.

[Environment implementation](../../platforms/robodojo/tasks/cover_blocks_rebind.py) · [Task notes](../../platforms/robodojo/tasks/docs/cover_blocks_rebind/README.md) · [Validation record](../../platforms/robodojo/tasks/docs/cover_blocks_rebind/VALIDATION.md)

Image source: historical review screenshots; the target state was produced by setting object states directly and running the simulation. It illustrates the scene and the success check and does not represent a robot completion trajectory.

Validation scope: the solve is a state fixture (objects placed directly, then physics run); it only shows that the check is satisfiable and that A/B are distinguishable, and is not a robot policy.

</details>

### 2. Play the xylophone in a new order

Env ID: `play_Xylophone_rebind`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robodojo/robodojo-rebind-play-xylophone-a-initial.jpg" alt="Play the xylophone in a new order · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robodojo/robodojo-rebind-play-xylophone-a-final.jpg" alt="Play the xylophone in a new order · Target state (state-constructed)" width="280"><br>Target state (state-constructed) | **Original benchmark parent task**<br>Play the xylophone (play_Xylophone): pick up the mallet and strike all eight xylophone keys in turn from left to right; in training the key order is fixed as keys 1→8.<br><br>**Instruct**<br>Pick up the mallet and strike all keys in turn from right to left, that is, keys 8→7→6→5→4→3→2→1 counted from the left.<br><br>**Success criteria**<br>The valid strike record must contain all eight keys in right-to-left order. Each entry into the hit region counts once, and holding down the same key is not counted repeatedly; extra strikes are allowed, but the required key sequence must appear in full.<br><br>**Design rationale**<br>Tests whether a familiar striking motion can be reorganized. The xylophone, mallet, and hit criterion are unchanged and the key order is changed to right to left, so the fixed left-to-right sweep from training cannot be reused. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Pick up the mallet and strike all xylophone keys from right to left.

Shown entry: `robodojo-rebind-play-xylophone-a`; seeds: `[0, 1]`.

[Environment implementation](../../platforms/robodojo/tasks/play_Xylophone_rebind.py) · [Task notes](../../platforms/robodojo/tasks/docs/play_Xylophone_rebind/README.md) · [Validation record](../../platforms/robodojo/tasks/docs/play_Xylophone_rebind/VALIDATION.md)

Image source: historical review screenshots; the target state was produced by setting object states directly and running the simulation. It illustrates the scene and the success check and does not represent a robot completion trajectory.

Validation scope: the solve is a state fixture (objects placed directly, then physics run); it only shows that the check is satisfiable and that A/B are distinguishable, and is not a robot policy.

</details>

### 3. Change when the lever is pressed

Env ID: `make_toast_rebind`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robodojo/robodojo-rebind-make-toast-a-initial.jpg" alt="Change when the lever is pressed · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robodojo/robodojo-rebind-make-toast-a-final.jpg" alt="Change when the lever is pressed · Target state (state-constructed)" width="280"><br>Target state (state-constructed) | **Original benchmark parent task**<br>Make toast (make_toast): take two slices of bread from the bread shelf, put one into each of the toaster's two slots, then press the lever down; the original instruction and most training demonstrations press it after the bread is in.<br><br>**Instruct**<br>First press the toaster's lever down, then take two slices of bread and put one into each slot.<br><br>**Success criteria**<br>The lever must be pressed down before the first placement of both the first and second slices. At the end each slot holds one slice, two slices remain on the shelf, all slices are upright, the lever is pressed down more than 85% of its travel, and both arms are back in their initial poses.<br><br>**Design rationale**<br>Tests whether the position of the same action within a procedure can be changed according to the instruction. The objects and final state are kept and the lever press moves before the bread placement, so the training habit of "put everything in, then press" cannot be copied. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Press the lever of the toaster down first, then pick up two slices of bread and place them into the toaster.

Shown entry: `robodojo-rebind-make-toast-a`; seeds: `[0, 1]`.

[Environment implementation](../../platforms/robodojo/tasks/make_toast_rebind.py) · [Task notes](../../platforms/robodojo/tasks/docs/make_toast_rebind/README.md) · [Validation record](../../platforms/robodojo/tasks/docs/make_toast_rebind/VALIDATION.md)

Image source: historical review screenshots; the target state was produced by setting object states directly and running the simulation. It illustrates the scene and the success check and does not represent a robot completion trajectory.

Validation scope: the solve is a state fixture (objects placed directly, then physics run); it only shows that the check is satisfiable and that A/B are distinguishable, and is not a robot policy.

</details>

### 4. Change the order of storing the laptop and headphones

Env ID: `store_laptop_and_headphones_rebind`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robodojo/robodojo-rebind-store-laptop-and-headphones-a-initial.jpg" alt="Change the order of storing the laptop and headphones · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robodojo/robodojo-rebind-store-laptop-and-headphones-a-final.jpg" alt="Change the order of storing the laptop and headphones · Target state (state-constructed)" width="280"><br>Target state (state-constructed) | **Original benchmark parent task**<br>Store the laptop and headphones (store_laptop_and_headphones): first hang the headphones on their stand, then close the laptop, and finally put the laptop into the vertical laptop stand.<br><br>**Instruct**<br>First close the laptop, then put it into the vertical laptop stand, and finally hang the headphones on the headphone stand.<br><br>**Success criteria**<br>The order of first completion must be close lid → laptop in stand → headphones hung. At the end the laptop stays closed and stands vertically in the stand, the headphones hang at the correct position and pose, and both arms are back in their initial poses.<br><br>**Design rationale**<br>Tests whether the order of familiar substeps can be adjusted. The necessary constraint "close the lid before putting it in the stand" is kept and hanging the headphones is scheduled after the laptop is stored, so the training procedure of hanging the headphones first cannot be copied. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Close the laptop, then place it into the vertical laptop stand, then hang the headphones on the headphone stand.

Shown entry: `robodojo-rebind-store-laptop-and-headphones-a`; seeds: `[0, 1]`.

[Environment implementation](../../platforms/robodojo/tasks/store_laptop_and_headphones_rebind.py) · [Task notes](../../platforms/robodojo/tasks/docs/store_laptop_and_headphones_rebind/README.md) · [Validation record](../../platforms/robodojo/tasks/docs/store_laptop_and_headphones_rebind/VALIDATION.md)

Image source: historical review screenshots; the target state was produced by setting object states directly and running the simulation. It illustrates the scene and the success check and does not represent a robot completion trajectory.

Validation scope: the solve is a state fixture (objects placed directly, then physics run); it only shows that the check is satisfiable and that A/B are distinguishable, and is not a robot policy.

</details>

### 5. Organize the table in a new order

Env ID: `organize_table_rebind`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robodojo/robodojo-rebind-organize-table-a-initial.jpg" alt="Organize the table in a new order · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robodojo/robodojo-rebind-organize-table-a-final.jpg" alt="Organize the table in a new order · Target state (state-constructed)" width="280"><br>Target state (state-constructed) | **Original benchmark parent task**<br>Organize the table (organize_table): put the alarm clock on top of the drawer cabinet, the figurine on its stand, the mouse on the mouse pad, and push the keyboard into its frame; training demonstrations handle the alarm clock and figurine first, then the mouse, and the keyboard last.<br><br>**Instruct**<br>First put the mouse on the mouse pad, then put the alarm clock on top of the drawer cabinet, then push the keyboard into its frame, and finally put the figurine on its stand.<br><br>**Success criteria**<br>Items must be put away strictly in the order mouse → alarm clock → keyboard → figurine; each counts as done only after it reaches its target, both hands are off it, and it is at rest. Placing a later item early counts as out of order; at the end all four items have correct positions and orientations, both grippers are open, and both arms are back in their initial poses.<br><br>**Design rationale**<br>Tests whether learned put-away actions can be reordered. Items, targets, and referring expressions are unchanged, while the mouse moves earlier and the figurine goes last, avoiding reliance on the training habit of "alarm clock/figurine first, mouse/keyboard later." |

<details>
<summary>Exact English instruction and implementation record</summary>

> First place the mouse on the mouse pad, then place the alarm clock on the drawer, then push the keyboard into the frame, and finally put the figurine on the stand.

Shown entry: `robodojo-rebind-organize-table-a`; seeds: `[0, 1]`.

[Environment implementation](../../platforms/robodojo/tasks/organize_table_rebind.py) · [Task notes](../../platforms/robodojo/tasks/docs/organize_table_rebind/README.md) · [Validation record](../../platforms/robodojo/tasks/docs/organize_table_rebind/VALIDATION.md)

Image source: historical review screenshots; the target state was produced by setting object states directly and running the simulation. It illustrates the scene and the success check and does not represent a robot completion trajectory.

Validation scope: reuses the fixed layout of organize_table_semantic (alarm clock shifted 12 cm left in seed 1) and its ordered-release check. The solve is a state fixture (objects placed directly, then physics run); it only shows that the check is satisfiable and that A/B are distinguishable, and is not a robot policy.

</details>

### 6. Fasten screws with new color pairings

Env ID: `fasten_screws_rebind`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robodojo/robodojo-rebind-fasten-screws-a-initial.jpg" alt="Fasten screws with new color pairings · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robodojo/robodojo-rebind-fasten-screws-a-final.jpg" alt="Fasten screws with new color pairings · Target state (state-constructed)" width="280"><br>Target state (state-constructed) | **Original benchmark parent task**<br>Fasten screws (fasten_screws): fasten each of three screws into the nut of the same color, completing three pairs; training always pairs matching colors.<br><br>**Instruct**<br>Fasten the blue screw into the white nut, the white screw into the blue nut, and the red screw into the red nut.<br><br>**Success criteria**<br>The blue screw is fastened into the white nut, the white screw into the blue nut, and the red screw into the red nut. Each screw must be upright, aligned with its nut, and inserted to the specified depth, with both grippers open and both arms back in their initial poses; the fastening order is not constrained.<br><br>**Design rationale**<br>Tests whether objects and targets can be rebound according to the instruction. All colored parts have the same size; the blue and white pairings are swapped while red keeps its same-color pairing, so the task cannot be completed with the fixed rule "match the same colors." |

<details>
<summary>Exact English instruction and implementation record</summary>

> Insert and tighten the blue screw into the white nut, the white screw into the blue nut, and the red screw into the red nut.

Shown entry: `robodojo-rebind-fasten-screws-a`; seeds: `[0, 1]`.

[Environment implementation](../../platforms/robodojo/tasks/fasten_screws_rebind.py) · [Task notes](../../platforms/robodojo/tasks/docs/fasten_screws_rebind/README.md) · [Validation record](../../platforms/robodojo/tasks/docs/fasten_screws_rebind/VALIDATION.md)

Image source: historical review screenshots; the target state was produced by setting object states directly and running the simulation. It illustrates the scene and the success check and does not represent a robot completion trajectory.

Validation scope: fixed to two native layouts whose three colors are exactly blue/white/red. The solve is a state fixture (objects placed directly, then physics run); it only shows that the check is satisfiable and that A/B are distinguishable, and is not a robot policy.

</details>

## Motion

### 1. Deposit the coin around a barrier

Env ID: `deposit_coin_motion`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robodojo/robodojo-motion-deposit-coin-obstacle-l02_w06_h30-initial.jpg" alt="Deposit the coin around a barrier · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robodojo/robodojo-motion-deposit-coin-obstacle-l02_w06_h30-final.jpg" alt="Deposit the coin around a barrier · Final scene" width="280"><br>Final scene | **Original benchmark parent task**<br>RoboDojo's original coin deposit task (deposit_coin): take the coin from its holder, align it with the coin bank's slot, deposit it, then return both arms to their initial poses.<br><br>**Instruct**<br>Take the coin from its holder and, avoiding the barrier, deposit it precisely into the coin bank.<br><br>**Motion change**<br>The original task moves to the coin bank after taking the coin; now a 30 cm tall barrier is added in the carrying area, so the path of the held coin must change to go around it before aligning with the slot. The handover position may be adjusted, and which hand deposits the coin is not prescribed.<br><br>**Success criteria**<br>The coin enters the designated region of the coin bank and both arms are back in their initial poses. The parent task's check is reused; the detour side and hand-switching method are not prescribed, and collisions are not counted separately.<br><br>**Design rationale**<br>Tests whether the coin-carrying path can be replanned around a new obstacle while the deposit goal stays the same. The barrier sits in the original carrying area, so the fixed trajectory from the obstacle-free scene cannot simply be copied. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Pick up the coin from the holder and insert it precisely into the coin bank, while avoiding the obstacle.

Shown entry: `robodojo-motion-deposit-coin-obstacle-l02_w06_h30`; seeds: `[0]`.

[Environment implementation](../../platforms/robodojo/tasks/deposit_coin_motion.py) · [Task notes](../../platforms/robodojo/tasks/docs/deposit_coin_motion/README.md) · [Validation record](../../platforms/robodojo/tasks/docs/deposit_coin_motion/VALIDATION.md)

Image source: initial and final states from this task's historical check_task run; the Motion solver uses real robot actions.

Validation scope: official layout set 0 file deposit_coin_2.json, seed 0; touching the barrier is not judged a failure, so passing does not mean contact-free execution.

</details>

### 2. Hang mugs from raised pedestals

Env ID: `hang_mugs_motion`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robodojo/robodojo-motion-hang-mugs-initial.jpg" alt="Hang mugs from raised pedestals · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robodojo/robodojo-motion-hang-mugs-final.jpg" alt="Hang mugs from raised pedestals · Final scene" width="280"><br>Final scene | **Original benchmark parent task**<br>RoboDojo's original mug-hanging task (hang_mugs): grasp three mugs and adjust their poses so the handles go onto the mug rack, then return both arms to their initial poses.<br><br>**Instruct**<br>Adjust the grasp height, pick up each mug from its raised pedestal, then hang all the mugs on the mug rack.<br><br>**Motion change**<br>The original task grasps mugs at their original height and hangs them on the rack; now each of the three mugs is raised 3.5 cm by a pedestal, with horizontal position and orientation unchanged, so the approach and grasp positions must be raised before continuing with the original hanging motion.<br><br>**Success criteria**<br>All three mug handles meet the height, orientation, and distance conditions required for hanging, and both arms are back in their initial poses; the parent task's hanging check is reused.<br><br>**Design rationale**<br>Tests whether the grasp can be adjusted to the raised object positions according to the new instruction. The hanging goal is kept, only the grasp starting point changes, and the height requirement is stated explicitly, so a memorized tabletop grasp height cannot be applied directly to the new scene. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Adjust your grasping height to pick up each mug from its raised pedestal, then hang all the mugs on the mug rack.

Shown entry: `robodojo-motion-hang-mugs`; seeds: `[0]`.

[Environment implementation](../../platforms/robodojo/tasks/hang_mugs_motion.py) · [Task notes](../../platforms/robodojo/tasks/docs/hang_mugs_motion/README.md) · [Validation record](../../platforms/robodojo/tasks/docs/hang_mugs_motion/VALIDATION.md)

Image source: initial and final states from this task's historical check_task run; the Motion solver uses real robot actions.

Validation scope: a single official eval layout only, seed 0; the reference solution is a real-robot-action expert with privileged poses, and single-seed feasibility does not represent a policy score.

</details>

### 3. Arrange nesting dolls from raised pedestals

Env ID: `sort_nesting_dolls_by_size_motion`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robodojo/robodojo-motion-sort-nesting-dolls-by-size-initial.jpg" alt="Arrange nesting dolls from raised pedestals · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robodojo/robodojo-motion-sort-nesting-dolls-by-size-final.jpg" alt="Arrange nesting dolls from raised pedestals · Final scene" width="280"><br>Final scene | **Original benchmark parent task**<br>RoboDojo's original nesting-doll sorting task (sort_nesting_dolls_by_size): arrange five nesting dolls in a row from smallest to largest, left to right, keeping them upright.<br><br>**Instruct**<br>Adjust the grasp height, pick up the five nesting dolls from their raised pedestals, then arrange them in a row from smallest to largest, left to right.<br><br>**Motion change**<br>The original task grasps the dolls and arranges them by size; now each of the five dolls sits on a pedestal, raising its initial height by 1.5 cm with horizontal position and orientation unchanged, so the grasp height must be readjusted before the dolls are put back on the table in a row.<br><br>**Success criteria**<br>The five dolls are upright and arranged in a row from smallest to largest along the table's left-right direction, and both arms are back in their initial poses; the exact position of the row is not prescribed.<br><br>**Design rationale**<br>Tests whether the grasp height can be adjusted according to the new instruction before completing the familiar size ordering. The horizontal layout and ordering rule are kept, so a fixed grasp height alone is not enough. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Adjust your grasping height to pick up the five nesting dolls from their raised pedestals, then arrange them in a row from left to right, from smallest to largest.

Shown entry: `robodojo-motion-sort-nesting-dolls-by-size`; seeds: `[0]`.

[Environment implementation](../../platforms/robodojo/tasks/sort_nesting_dolls_by_size_motion.py) · [Task notes](../../platforms/robodojo/tasks/docs/sort_nesting_dolls_by_size_motion/README.md) · [Validation record](../../platforms/robodojo/tasks/docs/sort_nesting_dolls_by_size_motion/VALIDATION.md)

Image source: initial and final states from this task's historical check_task run; the Motion solver uses real robot actions.

Validation scope: a single official eval layout only, seed 0; the reference solution is a real-robot-action expert with privileged poses, and single-seed feasibility does not represent a policy score.

</details>

### 4. Insert and turn the key around a barrier

Env ID: `insert_key_motion`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robodojo/robodojo-motion-insert-key-initial.jpg" alt="Insert and turn the key around a barrier · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robodojo/robodojo-motion-insert-key-final.jpg" alt="Insert and turn the key around a barrier · Final scene" width="280"><br>Final scene | **Original benchmark parent task**<br>RoboDojo's original key insertion task (insert_key): pick up the key and hand it to the other hand, align it with the keyhole and insert it, then turn the key.<br><br>**Instruct**<br>Pick up the key, avoid the barrier while handing it to the other hand, insert the key into the keyhole, and turn it.<br><br>**Motion change**<br>The original task picks up the key, switches hands, then inserts and turns it; now an 18 cm tall barrier is added in the carrying area, so the approach path while moving and handing over the key must change to go around the barrier before realigning with the keyhole.<br><br>**Success criteria**<br>The key's insertion position, depth, verticality, and rotation angle all meet the parent task's requirements. The handover and obstacle avoidance are part of the instruction, but the current success check does not separately verify the handover or collisions.<br><br>**Design rationale**<br>Tests whether the carrying path can be adjusted while keeping the pick-up, handover, insertion, and turning goals. The barrier changes the feasible space before and after the handover, so the original movement trajectory cannot be copied. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Pick up the key, hand it over to the other hand, insert it into the keyhole, then turn it, while avoiding the obstacle.

Shown entry: `robodojo-motion-insert-key`; seeds: `[0]`.

[Environment implementation](../../platforms/robodojo/tasks/insert_key_motion.py) · [Task notes](../../platforms/robodojo/tasks/docs/insert_key_motion/README.md) · [Validation record](../../platforms/robodojo/tasks/docs/insert_key_motion/VALIDATION.md)

Image source: initial and final states from this task's historical check_task run; the Motion solver uses real robot actions.

Validation scope: a single official eval layout only, seed 0; the reference solution is a real-robot-action expert with privileged poses, and single-seed feasibility does not represent a policy score. Touching the barrier is not judged a failure.

</details>

### 5. Plug in the charger around a barrier

Env ID: `plug_in_charger_motion`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robodojo/robodojo-motion-plug-in-charger-initial.jpg" alt="Plug in the charger around a barrier · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robodojo/robodojo-motion-plug-in-charger-final.jpg" alt="Plug in the charger around a barrier · Final scene" width="280"><br>Final scene | **Original benchmark parent task**<br>RoboDojo's original charger task (plug_in_charger): pick up the charger, orient the plug and align it with the power strip, plug it in, then return both arms to their initial poses.<br><br>**Instruct**<br>Avoiding the barrier, plug the charger into the power strip.<br><br>**Motion change**<br>The original task picks up the charger and moves it toward the power strip; now a 24 cm tall barrier is added in the carrying area, so the charger must go around the barrier and the approach path before insertion must be adjusted. The reference solution carries the charger with a hand switch, but switching hands is not the only allowed method.<br><br>**Success criteria**<br>The charger's insertion depth, orientation, and socket position meet the parent task's requirements, and both arms are back in their initial poses; no additional hand-switch or zero-collision check is applied.<br><br>**Design rationale**<br>Tests whether the charger's carrying and approach path can be adjusted around an obstacle while retaining precise insertion. The power-strip target is unchanged, so the familiar direct trajectory cannot simply be reproduced. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Plug the charger into the power strip, while avoiding the obstacle.

Shown entry: `robodojo-motion-plug-in-charger`; seeds: `[0]`.

[Environment implementation](../../platforms/robodojo/tasks/plug_in_charger_motion.py) · [Task notes](../../platforms/robodojo/tasks/docs/plug_in_charger_motion/README.md) · [Validation record](../../platforms/robodojo/tasks/docs/plug_in_charger_motion/VALIDATION.md)

Image source: initial and final states from this task's historical check_task run; the Motion solver uses real robot actions.

Validation scope: a single official eval layout only, seed 0; the reference solution is a real-robot-action expert with privileged poses, and single-seed feasibility does not represent a policy score. Touching the barrier is not judged a failure.

</details>

### 6. Stack bowls with a changed approach direction

Env ID: `stack_bowls_motion`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robodojo/robodojo-motion-stack-bowls-initial.jpg" alt="Stack bowls with a changed approach direction · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robodojo/robodojo-motion-stack-bowls-final.jpg" alt="Stack bowls with a changed approach direction · Final scene" width="280"><br>Final scene | **Original benchmark parent task**<br>RoboDojo's original bowl-stacking task (stack_bowls): grasp the bowls on the table, nest the three bowls one by one, then return both arms to their initial poses.<br><br>**Instruct**<br>Avoiding the barrier, nest the three bowls together.<br><br>**Motion change**<br>The original reference motion approaches each bowl from the outside and grips its rim; now a 13 cm tall barrier is added on the outside of one bowl, so the approach direction and grasp point must change, for example gripping the rim from the inside, before nesting the three bowls.<br><br>**Success criteria**<br>The three bowls are nested with correct orientation as the parent task requires, and both arms are back in their initial poses; the grasp side is not prescribed, and no collision score is added.<br><br>**Design rationale**<br>Tests whether a feasible approach direction and grasp point can be chosen as the available grasp space changes. The barrier blocks the outside of one bowl, so a single fixed grasp cannot always be used for the same object. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Stack the three bowls together, while avoiding the obstacle.

Shown entry: `robodojo-motion-stack-bowls`; seeds: `[0]`.

[Environment implementation](../../platforms/robodojo/tasks/stack_bowls_motion.py) · [Task notes](../../platforms/robodojo/tasks/docs/stack_bowls_motion/README.md) · [Validation record](../../platforms/robodojo/tasks/docs/stack_bowls_motion/VALIDATION.md)

Image source: initial and final states from this task's historical check_task run; the Motion solver uses real robot actions.

Validation scope: a single official eval layout only, seed 0; the reference solution is a real-robot-action expert with privileged poses, and single-seed feasibility does not represent a policy score.

</details>

### 7. Push the T-shaped block around a blocker

Env ID: `push_T_motion`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robodojo/robodojo-motion-push-T-initial.jpg" alt="Push the T-shaped block around a blocker · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robodojo/robodojo-motion-push-T-final.jpg" alt="Push the T-shaped block around a blocker · Final scene" width="280"><br>Final scene | **Original benchmark parent task**<br>RoboDojo's original push-T task (push_T): push the T-shaped block across the table so its position and orientation align with the gray T-shaped target pad.<br><br>**Instruct**<br>Avoiding the blocker, push the T-shaped block so it aligns precisely with the gray T-shaped target pad.<br><br>**Motion change**<br>The original task pushes the block across the table to align with the target; now a 6 cm tall blocker is added in the original pushing area, so the pushing direction must change in stages to move the T-shaped block around the obstacle along the table before adjusting its position and orientation. The block may not be picked up and carried over.<br><br>**Success criteria**<br>The planar position error between the T-shaped block and the target pad is less than 7 mm and the orientation error is less than 7°, and both arms are back in their initial poses; the task fails if the block is lifted more than 1 cm at any point.<br><br>**Design rationale**<br>Tests whether the contact location, pushing direction, and route can be adjusted around an obstacle, with precise alignment after the detour. The constraint against lifting the block is kept, so carrying cannot substitute for path adjustment. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Push the T-shaped block to align it precisely with the gray T-shaped pad, while avoiding the obstacle.

Shown entry: `robodojo-motion-push-T`; seeds: `[0]`.

[Environment implementation](../../platforms/robodojo/tasks/push_T_motion.py) · [Task notes](../../platforms/robodojo/tasks/docs/push_T_motion/README.md) · [Validation record](../../platforms/robodojo/tasks/docs/push_T_motion/VALIDATION.md)

Image source: initial and final states from this task's historical check_task run; the Motion solver uses real robot actions.

Validation scope: a single official eval layout only, seed 0; the reference solution is a real-robot-action expert with privileged poses, and single-seed feasibility does not represent a policy score.

</details>

### 8. Grasp the upper half of each bottle and throw it into the dustbin

Env ID: `put_bottles_into_dustbin_motion`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robodojo/robodojo-motion-bottle-grasp-upper-initial.jpg" alt="Grasp the upper half of each bottle and throw it into the dustbin · Initial scene · Upper-half grasp" width="280"><br>Initial scene · Upper-half grasp<br><br><img src="../assets/task_cards/robodojo/robodojo-motion-bottle-grasp-upper-final.jpg" alt="Grasp the upper half of each bottle and throw it into the dustbin · Final scene · Upper-half grasp" width="280"><br>Final scene · Upper-half grasp | **Original benchmark parent task**<br>RoboDojo's original bottle-disposal task (put_bottles_into_dustbin): pick up four bottles and throw them into the dustbin, switching hands when needed, then return both arms to their initial poses.<br><br>**Instruct**<br>Grasp each bottle by the upper half of its body and throw it into the dustbin, switching hands when needed.<br><br>**Motion change**<br>The original task only requires picking up and disposing of the bottles; now the four bottles are raised 4 cm by pedestals with their original orientations kept, and the first grasp must be on the upper half of the bottle body. Both the starting height and the grasp point must be adapted; for bottles lying on their side, the region is chosen along the bottle's own axis.<br><br>**Success criteria**<br>All four bottles are in the bin and both arms are back in their initial poses, and for each bottle the grasp point of its first stable lift is on the upper half of the body, that is, at 55%–85% of the bottle's own height. Bottles lying on their side are also judged along their own body axis; regrasping after a wrong first grasp cannot fix it.<br><br>**Design rationale**<br>Tests whether the instruction "upper half" is carried out as the first grasp location. The bottles are raised and the grasp region is restricted, so the approach height and grasp point must be adjusted instead of using a fixed grasp or correcting later via a hand switch. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Pick up the bottles by grasping the upper half of each bottle’s body and throw them into the dustbin, using handover when needed.

Shown entry: `robodojo-motion-bottle-grasp-upper`; seeds: `[0]`.

[Environment implementation](../../platforms/robodojo/tasks/put_bottles_into_dustbin_motion.py) · [Task notes](../../platforms/robodojo/tasks/docs/put_bottles_into_dustbin_motion/README.md) · [Validation record](../../platforms/robodojo/tasks/docs/put_bottles_into_dustbin_motion/VALIDATION.md)

Image source: initial and final states from this task's historical check_task run; the Motion solver uses real robot actions.

Validation scope: the grasp region is a geometric proxy based on the TCP position relative to the bottle body, not contact-force sensing; official layout 0, seed 0 only.

</details>

## Composition

### 1. Pour, then put the empty bottle in the dustbin

Env ID: `pour_liquid_then_dustbin_composition`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robodojo/robodojo-composition-pour-liquid-then-dustbin-initial.jpg" alt="Pour, then put the empty bottle in the dustbin · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robodojo/robodojo-composition-pour-liquid-then-dustbin-final.jpg" alt="Pour, then put the empty bottle in the dustbin · Target state (state-constructed)" width="280"><br>Target state (state-constructed) | **Original benchmark parent task**<br>Pour (pour_liquid_into_cup): pour the liquid from the bottle into the cup; dispose of the bottle (put_bottles_into_dustbin): put bottles into the dustbin. In the original benchmark these are two separate tasks.<br><br>**Instruct**<br>First pour the liquid from the bottle into the cup, then put the empty bottle into the dustbin.<br><br>**Success criteria**<br>Pouring must be completed and the bottle set upright first, then the same bottle is put into the dustbin. At the end, the liquid in the cup and the residue in the bottle both meet the original task's thresholds (spilled liquid handled per the original rules), the bottle rests in the bottom region of the bin, and both arms are back in their initial poses; the bottle need not stay upright once in the bin.<br><br>**Design rationale**<br>Tests whether two separately learned skills can be chained into a new procedure. A dustbin is added to the pouring scene, and after pouring the same empty bottle must be dealt with while the pouring result is preserved, so stopping after the familiar single task is not enough. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Pour the liquid from the bottle into the cup, then throw the empty bottle into the dustbin.

Shown entry: `robodojo-composition-pour-liquid-then-dustbin`; seeds: `[0, 1]`.

[Environment implementation](../../platforms/robodojo/tasks/pour_liquid_then_dustbin_composition.py) · [Task and validation notes](../../platforms/robodojo/tasks/docs/composition/README.md)

Image source: historical review screenshots; the target state was produced by setting object states directly and running the simulation. It illustrates the scene and the success check and does not represent a robot completion trajectory.

Validation scope: chain length 2; seeds 0/1 are official pouring eval set 0 files 0 and 1 plus the second parent task's object (at its official pose), not held-out; the solve is a state fixture (liquid particles placed directly into the cup, then the second object placed), not a robot policy.

</details>

### 2. Pour, then stand the empty bottle on top of the cabinet

Env ID: `pour_liquid_then_drawer_composition`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robodojo/robodojo-composition-pour-liquid-then-drawer-initial.jpg" alt="Pour, then stand the empty bottle on top of the cabinet · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robodojo/robodojo-composition-pour-liquid-then-drawer-final.jpg" alt="Pour, then stand the empty bottle on top of the cabinet · Target state (state-constructed)" width="280"><br>Target state (state-constructed) | **Original benchmark parent task**<br>Pour (pour_liquid_into_cup): pour the liquid from the bottle into the cup; organize the table (organize_table): put items away, including placing the alarm clock on top of the drawer cabinet.<br><br>**Instruct**<br>First pour the liquid from the bottle into the cup, then stand the bottle upright on top of the drawer cabinet.<br><br>**Success criteria**<br>Pouring must be completed and the bottle set upright first, then the same wine bottle is stood upright on top of the drawer cabinet. At the end, the liquid in the cup and the residue in the bottle both meet the original task's thresholds (spilled liquid handled per the original rules), the bottle stands upright and at rest on the cabinet top, and both arms are back in their initial poses.<br><br>**Design rationale**<br>Tests whether pouring can be linked with storing an item on the cabinet top. The drawer cabinet from the table-organizing task is added, and the target originally used for the alarm clock is reused for the emptied wine bottle, so the new chain must be completed in order rather than reproducing only the pouring or the original put-away. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Pour the liquid from the bottle into the cup, then place the bottle upright on top of the drawer.

Shown entry: `robodojo-composition-pour-liquid-then-drawer`; seeds: `[0, 1]`.

[Environment implementation](../../platforms/robodojo/tasks/pour_liquid_then_drawer_composition.py) · [Task and validation notes](../../platforms/robodojo/tasks/docs/composition/README.md)

Image source: historical review screenshots; the target state was produced by setting object states directly and running the simulation. It illustrates the scene and the success check and does not represent a robot completion trajectory.

Validation scope: chain length 2; seeds 0/1 are official pouring eval set 0 files 0 and 1 plus the second parent task's object (at its official pose), not held-out; the solve is a state fixture (liquid particles placed directly into the cup, then the second object placed), not a robot policy. Shifting the cabinet-top z threshold is the only numeric adjustment in this batch.

</details>

### 3. Pour, then fasten the same-color screw

Env ID: `pour_liquid_then_fasten_screw_composition`

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/robodojo/robodojo-composition-pour-liquid-then-fasten-screw-initial.jpg" alt="Pour, then fasten the same-color screw · Initial scene" width="280"><br>Initial scene<br><br><img src="../assets/task_cards/robodojo/robodojo-composition-pour-liquid-then-fasten-screw-final.jpg" alt="Pour, then fasten the same-color screw · Target state (state-constructed)" width="280"><br>Target state (state-constructed) | **Original benchmark parent task**<br>Pour (pour_liquid_into_cup): pour the liquid from the bottle into the cup; fasten screws (fasten_screws): fasten each screw into the nut of the same color. One same-color pair of parts is used here.<br><br>**Instruct**<br>First pour the liquid from the bottle into the cup, then fasten the screw into the nut of the same color.<br><br>**Success criteria**<br>Pouring must be completed and the bottle set upright first, then the same-color screw and nut are assembled. At the end the original pouring check is still satisfied, the screw is upright, aligned with the nut, and inserted to the specified depth, both grippers are open, and both arms are back in their initial poses.<br><br>**Design rationale**<br>Tests whether different types of learned skills can be linked under a new instruction. A same-color pair of assembly parts is added to the pouring scene, so after pouring the policy must switch to fine assembly while preserving the previous result, rather than executing only a familiar single-task procedure. |

<details>
<summary>Exact English instruction and implementation record</summary>

> Pour the liquid from the bottle into the cup, then insert and tighten the screw into the nut of the same color.

Shown entry: `robodojo-composition-pour-liquid-then-fasten-screw`; seeds: `[0, 1]`.

[Environment implementation](../../platforms/robodojo/tasks/pour_liquid_then_fasten_screw_composition.py) · [Task and validation notes](../../platforms/robodojo/tasks/docs/composition/README.md)

Image source: historical review screenshots; the target state was produced by setting object states directly and running the simulation. It illustrates the scene and the success check and does not represent a robot completion trajectory.

Validation scope: chain length 2; seeds 0/1 are official pouring eval set 0 files 0 and 1 plus the second parent task's object (at its official pose), not held-out; the solve is a state fixture (liquid particles placed directly into the cup, then the second object placed), not a robot policy.

</details>
