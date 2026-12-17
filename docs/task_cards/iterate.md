# Iterate Task Cards

[Back to platform index](README.md) · [Iterate spec](../specs/iterate.md)

Iterate uses **28 tasks** (15 RoboTwin 2.0, 13 RoboCasa365), five instances each. **E** tasks stress physical execution, **P** tasks need a strategy or an operation order the first attempt can reveal, **N** tasks are the platforms' native goals unchanged. Each card shows the instruction, the parent task and the frozen instances; P cards with images show frames from a second-attempt (B) episode.

| Platform | E | P | N | Total |
|---|---:|---:|---:|---:|
| RoboTwin 2.0 | 5 | 5 | 5 | 15 |
| RoboCasa365 | 5 | 4 | 4 | 13 |

## RoboTwin 2.0

### 1. RT-E-B

Env ID: `EccentricPush` · Category: Execution (E)

| Scene images | Task description |
|---|---|
| — | **Original benchmark parent task**<br>New scene (RoboTwin `Base_Task`)<br><br>**Instruct**<br>Push the orange box straight into the green outline, keeping it on the table and aligned with the outline.<br><br>**Instances**<br>seeds [100, 101, 102, 103, 104] |

<details>
<summary>Implementation record</summary>

Entry: `RT-E-B`; tags: `iterate:changed`, `calibration:physical`, `history:pilot`, `iterate:E`, `eval:robotwin-e-v3`.

[Suite](../../suites/robotwin/v1.0.json) · [Environment implementation](../../platforms/robotwin/tasks/iterate/physical_calibration.py)

</details>

### 2. RT-E-G

Env ID: `LongShaftInsertion` · Category: Execution (E)

| Scene images | Task description |
|---|---|
| — | **Original benchmark parent task**<br>New scene (RoboTwin `Base_Task`)<br><br>**Instruct**<br>Pick up the gray handle, insert its yellow shaft fully into the blue socket and hold it steady.<br><br>**Instances**<br>seeds [100, 101, 102, 103, 104] |

<details>
<summary>Implementation record</summary>

Entry: `RT-E-G`; tags: `iterate:changed`, `calibration:physical`, `history:pilot`, `iterate:E`.

[Suite](../../suites/robotwin/v1.0.json) · [Environment implementation](../../platforms/robotwin/tasks/iterate/mounted_peg.py)

</details>

### 3. RT-E2

Env ID: `ToolGeometry` · Category: Execution (E)

| Scene images | Task description |
|---|---|
| — | **Original benchmark parent task**<br>`beat_block_hammer`<br><br>**Instruct**<br>Strike the top face of the red block with a downward tap of the hammer head, then put the hammer back on the table.<br><br>**Instances**<br>seeds [100, 101, 102, 103, 104] |

<details>
<summary>Implementation record</summary>

Entry: `RT-E2`; tags: `iterate:changed`, `calibration:physical`, `history:pilot`, `iterate:E`, `eval:robotwin-e-v3`.

[Suite](../../suites/robotwin/v1.0.json) · [Environment implementation](../../platforms/robotwin/tasks/iterate/tool_geometry.py)

</details>

### 4. RT-E3

Env ID: `HeightCup` · Category: Execution (E)

| Scene images | Task description |
|---|---|
| — | **Original benchmark parent task**<br>`place_empty_cup`<br><br>**Instruct**<br>Put the empty cup upright on the coaster and release it.<br><br>**Instances**<br>seeds [100, 101, 102, 103, 104] |

<details>
<summary>Implementation record</summary>

Entry: `RT-E3`; tags: `iterate:changed`, `calibration:physical`, `history:pilot`, `iterate:E`, `eval:robotwin-e-v3`.

[Suite](../../suites/robotwin/v1.0.json) · [Environment implementation](../../platforms/robotwin/tasks/iterate/height_cup.py)

</details>

### 5. RT-E9

Env ID: `BimanualTray` · Category: Execution (E)

| Scene images | Task description |
|---|---|
| — | **Original benchmark parent task**<br>`lift_pot`<br><br>**Instruct**<br>Carry the tray with both hands and hold it level above the green pad.<br><br>**Instances**<br>seeds [100, 101, 102, 103, 104] |

<details>
<summary>Implementation record</summary>

Entry: `RT-E9`; tags: `iterate:changed`, `calibration:physical`, `history:pilot`, `iterate:E`, `eval:robotwin-e-v3`.

[Suite](../../suites/robotwin/v1.0.json) · [Environment implementation](../../platforms/robotwin/tasks/iterate/bimanual_tray.py)

</details>

### 6. RT-P4

Env ID: `SlidingCabinet` · Category: Planning (P)

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/iterate/RT-P4.jpg" alt="RT-P4 · Cross-attempt B" width="280"><br>Cross-attempt B | **Original benchmark parent task**<br>New scene (RoboTwin `Base_Task`)<br><br>**Instruct**<br>Slide the cabinet door open.<br><br>**What the second attempt has to change**<br>The door slides in one direction only; the first attempt shows which.<br><br>**Instances**<br>seeds [50000, 50001, 50002, 50003, 50004] |

<details>
<summary>Implementation record</summary>

Entry: `RT-P4`; tags: `iterate:changed`, `calibration:physical`, `history:pilot`, `iterate:P`.

[Suite](../../suites/robotwin/v1.0.json) · [Environment implementation](../../platforms/robotwin/tasks/iterate/planning.py)

</details>

### 7. RT-P5

Env ID: `PushPullSwitch` · Category: Planning (P)

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/iterate/RT-P5.png" alt="RT-P5 · Cross-attempt B" width="280"><br>Cross-attempt B | **Original benchmark parent task**<br>New scene (RoboTwin `Base_Task`)<br><br>**Instruct**<br>Activate the switch.<br><br>**What the second attempt has to change**<br>The switch rebounds when released; it stays on only if pressed forward and held.<br><br>**Instances**<br>seeds [50000, 50001, 50002, 50003, 50004] |

<details>
<summary>Implementation record</summary>

Entry: `RT-P5`; tags: `iterate:changed`, `calibration:physical`, `history:pilot`, `iterate:P`.

[Suite](../../suites/robotwin/v1.0.json) · [Environment implementation](../../platforms/robotwin/tasks/iterate/planning.py)

</details>

### 8. RT-P6

Env ID: `CardPickup` · Category: Planning (P)

| Scene images | Task description |
|---|---|
| — | **Original benchmark parent task**<br>New scene (RoboTwin `Base_Task`)<br><br>**Instruct**<br>Pick up the card.<br><br>**Instances**<br>seeds [50000, 50001, 50002, 50003, 50004] |

<details>
<summary>Implementation record</summary>

Entry: `RT-P6`; tags: `iterate:changed`, `calibration:physical`, `history:pilot`, `iterate:P`.

[Suite](../../suites/robotwin/v1.0.json) · [Environment implementation](../../platforms/robotwin/tasks/iterate/planning.py)

</details>

### 9. RT-P-A

Env ID: `CaptiveSlider` · Category: Planning (P)

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/iterate/RT-P-A.jpg" alt="RT-P-A · Cross-attempt B, operations 0/10/20" width="280"><br>Cross-attempt B, operations 0/10/20 | **Original benchmark parent task**<br>New scene (RoboTwin `Base_Task`)<br><br>**Instruct**<br>Place the orange workpiece from the blue fixture inside the green outline and release it.<br><br>**What the second attempt has to change**<br>The workpiece is captive in the rails of the fixture: a straight lift jams. It has to slide out along the rails before it can be lifted.<br><br>**Instances**<br>seeds [50000, 50001, 50002, 50003, 50004] |

<details>
<summary>Implementation record</summary>

Entry: `RT-P-A`; tags: `iterate:changed`, `calibration:physical`, `history:pilot`, `iterate:P`.

[Suite](../../suites/robotwin/v1.0.json) · [Environment implementation](../../platforms/robotwin/tasks/iterate/planning_calibration.py)

</details>

### 10. RT-P-G

Env ID: `FittedLid` · Category: Planning (P)

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/iterate/RT-P-G.png" alt="RT-P-G · Short (top) and Full (bottom) B episodes" width="280"><br>Short (top) and Full (bottom) B episodes | **Original benchmark parent task**<br>New scene (RoboTwin `Base_Task`)<br><br>**Instruct**<br>Remove the orange lid and leave it inside the green outline. Leave the blue case upright at its original location.<br><br>**What the second attempt has to change**<br>Lid and case are a tight fit: lifting the lid also lifts the case. The case has to be braced while the lid comes off.<br><br>**Instances**<br>seeds [50000, 50001, 50002, 50003, 50004] |

<details>
<summary>Implementation record</summary>

Entry: `RT-P-G`; tags: `iterate:changed`, `calibration:physical`, `history:pilot`, `iterate:P`.

[Suite](../../suites/robotwin/v1.0.json) · [Environment implementation](../../platforms/robotwin/tasks/iterate/planning_calibration.py)

</details>

### 11. RT-N-handover_block

Env ID: `handover_block` · Category: Native (N)

| Scene images | Task description |
|---|---|
| — | **Original benchmark parent task**<br>`handover_block`<br><br>**Instruct**<br>use the left arm to grasp the red block on the table, handover it to the right arm and place it on the blue pad<br><br>**Instances**<br>seeds [10002, 10003, 10004, 10005, 10006] |

<details>
<summary>Implementation record</summary>

Entry: `RT-N-handover_block`; tags: `iterate:N`, `eval:robotwin-native-final-v1`.

[Suite](../../suites/robotwin/v1.0.json)

</details>

### 12. RT-N-open_microwave

Env ID: `open_microwave` · Category: Native (N)

| Scene images | Task description |
|---|---|
| — | **Original benchmark parent task**<br>`open_microwave`<br><br>**Instruct**<br>Use one arm to open the microwave.<br><br>**Instances**<br>seeds [10002, 10003, 10004, 10005, 10006] |

<details>
<summary>Implementation record</summary>

Entry: `RT-N-open_microwave`; tags: `iterate:N`, `eval:robotwin-native-final-v1`.

[Suite](../../suites/robotwin/v1.0.json)

</details>

### 13. RT-N-place_empty_cup

Env ID: `place_empty_cup` · Category: Native (N)

| Scene images | Task description |
|---|---|
| — | **Original benchmark parent task**<br>`place_empty_cup`<br><br>**Instruct**<br>use an arm to place the empty cup on the coaster<br><br>**Instances**<br>seeds [10002, 10003, 10004, 10005, 10006] |

<details>
<summary>Implementation record</summary>

Entry: `RT-N-place_empty_cup`; tags: `iterate:N`, `eval:robotwin-native-final-v1`.

[Suite](../../suites/robotwin/v1.0.json)

</details>

### 14. RT-N-move_stapler_pad

Env ID: `move_stapler_pad` · Category: Native (N)

| Scene images | Task description |
|---|---|
| — | **Original benchmark parent task**<br>`move_stapler_pad`<br><br>**Instruct**<br>use appropriate arm to move the stapler to a colored mat<br><br>**Instances**<br>seeds [10002, 10003, 10004, 10005, 10006] |

<details>
<summary>Implementation record</summary>

Entry: `RT-N-move_stapler_pad`; tags: `iterate:N`, `eval:robotwin-native-final-v1`.

[Suite](../../suites/robotwin/v1.0.json)

</details>

### 15. RT-N-stack_blocks_three

Env ID: `stack_blocks_three` · Category: Native (N)

| Scene images | Task description |
|---|---|
| — | **Original benchmark parent task**<br>`stack_blocks_three`<br><br>**Instruct**<br>build a three-block stack at the center by placing the red block first, the green block on red, and the blue block on green<br><br>**Instances**<br>seeds [10002, 10003, 10004, 10005, 10006] |

<details>
<summary>Implementation record</summary>

Entry: `RT-N-stack_blocks_three`; tags: `iterate:N`, `eval:robotwin-native-final-v1`.

[Suite](../../suites/robotwin/v1.0.json)

</details>

## RoboCasa365

### 16. RC-E-Spatula

Env ID: `DevExecutionV3Spatula` · Category: Execution (E)

| Scene images | Task description |
|---|---|
| — | **Original benchmark parent task**<br>`StirVegetables`<br><br>**Instruct**<br>Use the spatula to push the lime across the line onto the empty half of the pot. Leave the cucumber on its original side.<br><br>**Instances**<br>seeds [0, 1, 2, 3, 4] |

<details>
<summary>Implementation record</summary>

Entry: `RC-E-Spatula`; tags: `dev:execution-v3`, `iterate:E`.

[Suite](../../suites/robocasa365/v1.0.json) · [Environment implementation](../../platforms/robocasa365/execution_v3.py)

</details>

### 17. RC-E-Spout

Env ID: `DevExecutionV3Spout` · Category: Execution (E)

| Scene images | Task description |
|---|---|
| — | **Original benchmark parent task**<br>`TurnSinkSpout`<br><br>**Instruct**<br>Rotate the faucet spout so that the running water flows into the cup, then withdraw your hand.<br><br>**Instances**<br>seeds [0, 1, 2, 3, 4] |

<details>
<summary>Implementation record</summary>

Entry: `RC-E-Spout`; tags: `dev:execution-v3`, `iterate:E`.

[Suite](../../suites/robocasa365/v1.0.json) · [Environment implementation](../../platforms/robocasa365/execution_v3.py)

</details>

### 18. RC-E-Straw

Env ID: `DevExecutionV3Straw` · Category: Execution (E)

| Scene images | Task description |
|---|---|
| — | **Original benchmark parent task**<br>`DeliverStraw`<br><br>**Instruct**<br>Insert the held straw through the lid until the lower end is at least 22 mm below the lid. Release it and leave it stable.<br><br>**Instances**<br>seeds [0, 1, 2, 3, 4] |

<details>
<summary>Implementation record</summary>

Entry: `RC-E-Straw`; tags: `dev:execution-v3`, `iterate:E`.

[Suite](../../suites/robocasa365/v1.0.json) · [Environment implementation](../../platforms/robocasa365/execution_v3.py)

</details>

### 19. RC-E-Pour

Env ID: `DevExecutionV3Pour` · Category: Execution (E)

| Scene images | Task description |
|---|---|
| — | **Original benchmark parent task**<br>`PanTransfer`<br><br>**Instruct**<br>Pour the lemon wedge from the pan into the small serving bowl without spilling it. Return the pan to the stove and release it.<br><br>**Instances**<br>seeds [0, 1, 2, 3, 4] |

<details>
<summary>Implementation record</summary>

Entry: `RC-E-Pour`; tags: `dev:execution-v3`, `iterate:E`, `dev:pour-slot-repair`.

[Suite](../../suites/robocasa365/v1.0.json) · [Environment implementation](../../platforms/robocasa365/execution_v3.py)

</details>

### 20. RC-E-Slot

Env ID: `DevExecutionBrassSlot` · Category: Execution (E)

| Scene images | Task description |
|---|---|
| — | **Original benchmark parent task**<br>`PackFruitContainer`<br><br>**Instruct**<br>You are holding a plate above one end of the brass drying rack. Move it to the opposite end of the same rack. Lower it into the slot between the guides there and release it so the rack supports it.<br><br>**Instances**<br>seeds [0, 1, 2, 3, 4] |

<details>
<summary>Implementation record</summary>

Entry: `RC-E-Slot`; tags: `dev:execution-v3`, `iterate:E`, `dev:pour-slot-repair`.

[Suite](../../suites/robocasa365/v1.0.json) · [Environment implementation](../../platforms/robocasa365/execution_v3_rack.py)

</details>

### 21. RC-P-Route

Env ID: `DevPlanningV3Route` · Category: Planning (P)

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/iterate/RC-P-Route.png" alt="RC-P-Route · Cross-attempt B" width="280"><br>Cross-attempt B | **Original benchmark parent task**<br>`NavigateKitchen`<br><br>**Instruct**<br>Go around the island to the operating position in front of the sink and face the sink.<br><br>**What the second attempt has to change**<br>The direct route is blocked by the island; the robot must go around and stop aligned with the sink.<br><br>**Instances**<br>seeds [0, 1, 2, 3, 4] |

<details>
<summary>Implementation record</summary>

Entry: `RC-P-Route`; tags: `dev:planning-v3`, `iterate:P`.

[Suite](../../suites/robocasa365/v1.0.json) · [Environment implementation](../../platforms/robocasa365/planning_v3.py)

</details>

### 22. RC-P-DoorOrder

Env ID: `DevPlanningV3DoorOrder` · Category: Planning (P)

| Scene images | Task description |
|---|---|
| — | **Original benchmark parent task**<br>`CloseCabinet`<br><br>**Instruct**<br>Close both cabinet doors.<br><br>**Instances**<br>seeds [0, 1, 2, 3, 4] |

<details>
<summary>Implementation record</summary>

Entry: `RC-P-DoorOrder`; tags: `dev:planning-v3`, `iterate:P`.

[Suite](../../suites/robocasa365/v1.0.json) · [Environment implementation](../../platforms/robocasa365/planning_v3.py)

</details>

### 23. RC-P-Storage

Env ID: `DevPlanningV3Storage` · Category: Planning (P)

| Scene images | Task description |
|---|---|
| <img src="../assets/task_cards/iterate/RC-P-Storage.jpg" alt="RC-P-Storage · Cross-attempt B" width="280"><br>Cross-attempt B | **Original benchmark parent task**<br>`PickPlaceCounterToCabinet`<br><br>**Instruct**<br>Store the food container in the cabinet and close all cabinet doors.<br><br>**What the second attempt has to change**<br>Success needs both: the container inside and every door closed. A first attempt that leaves a door open fails.<br><br>**Instances**<br>seeds [0, 1, 2, 3, 4] |

<details>
<summary>Implementation record</summary>

Entry: `RC-P-Storage`; tags: `dev:planning-v3`, `iterate:P`.

[Suite](../../suites/robocasa365/v1.0.json) · [Environment implementation](../../platforms/robocasa365/planning_v3.py)

</details>

### 24. RC-P-Lid

Env ID: `DevPlanningV3Lid` · Category: Planning (P)

| Scene images | Task description |
|---|---|
| — | **Original benchmark parent task**<br>`PackFruitContainer`<br><br>**Instruct**<br>Open the container and place its lid on the counter.<br><br>**Instances**<br>seeds [0, 1, 2, 3, 4] |

<details>
<summary>Implementation record</summary>

Entry: `RC-P-Lid`; tags: `dev:planning-v3`, `iterate:P`.

[Suite](../../suites/robocasa365/v1.0.json) · [Environment implementation](../../platforms/robocasa365/planning_v3.py)

</details>

### 25. robocasa365-native-OpenDrawer

Env ID: `OpenDrawer` · Category: Native (N)

| Scene images | Task description |
|---|---|
| — | **Original benchmark parent task**<br>`OpenDrawer`<br><br>**Instruct**<br>The simulator's own instruction for the episode (native task).<br><br>**Instances**<br>seeds [10, 11, 12, 13, 14] |

<details>
<summary>Implementation record</summary>

Entry: `robocasa365-native-OpenDrawer`; tags: none (native).

[Suite](../../suites/robocasa365/v1.0.json)

</details>

### 26. robocasa365-native-OpenMicrowave

Env ID: `OpenMicrowave` · Category: Native (N)

| Scene images | Task description |
|---|---|
| — | **Original benchmark parent task**<br>`OpenMicrowave`<br><br>**Instruct**<br>The simulator's own instruction for the episode (native task).<br><br>**Instances**<br>seeds [10, 11, 12, 13, 14] |

<details>
<summary>Implementation record</summary>

Entry: `robocasa365-native-OpenMicrowave`; tags: none (native).

[Suite](../../suites/robocasa365/v1.0.json)

</details>

### 27. robocasa365-native-CoffeeSetupMug

Env ID: `CoffeeSetupMug` · Category: Native (N)

| Scene images | Task description |
|---|---|
| — | **Original benchmark parent task**<br>`CoffeeSetupMug`<br><br>**Instruct**<br>The simulator's own instruction for the episode (native task).<br><br>**Instances**<br>seeds [10, 11, 12, 13, 14] |

<details>
<summary>Implementation record</summary>

Entry: `robocasa365-native-CoffeeSetupMug`; tags: none (native).

[Suite](../../suites/robocasa365/v1.0.json)

</details>

### 28. robocasa365-native-PickPlaceCounterToCabinet

Env ID: `PickPlaceCounterToCabinet` · Category: Native (N)

| Scene images | Task description |
|---|---|
| — | **Original benchmark parent task**<br>`PickPlaceCounterToCabinet`<br><br>**Instruct**<br>The simulator's own instruction for the episode (native task).<br><br>**Instances**<br>seeds [10, 11, 12, 13, 14] |

<details>
<summary>Implementation record</summary>

Entry: `robocasa365-native-PickPlaceCounterToCabinet`; tags: none (native).

[Suite](../../suites/robocasa365/v1.0.json)

</details>
