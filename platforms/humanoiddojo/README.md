# HumanoidDojo (Unitree G1 + Dex3 three-finger hand / Wuji five-finger hand, GEAR-SONIC whole-body control)

**Humanoid, bimanual, whole-body mobile manipulation**

- **Upstream**: [HumanoidDojo-Benchmark](https://github.com/HumanoidDojo/HumanoidDojo-Benchmark) commit `93aa863`; MuJoCo 3.3.1 physics (2 ms) + the official GEAR-SONIC encoder/decoder (ONNX, CPU) + Isaac Sim 5.1 PathTracing rendering (640×480). For installation see [`env/`](env/install.sh).
- **Training data**: HF `HumanoidLab/HumanoidDojo`.
  - Main: 40 tasks (Apartment H01–H10, Office O01–O10, Retail R01–R10, Industry I01–I10), 50 teleoperation episodes each, LeRobot v2.1, `g1_sonic_dex3`, a single ego camera.
  - Each task has only one English instruction.
  - Tac/five-finger: four tasks S01–S04 (G1 + Wuji five-finger hand). This platform uses their scenes and control interface, not their data.
- **Action**
  - Main: 78-dim = SONIC token 64 + Dex3 hand joint targets 14 (per hand: thumb0..2, index0..1, middle0..1), 50 Hz, 10 physics steps per step.
  - five-finger: 104-dim = token 64 + Wuji joint targets 40, 50 Hz, 20 physics steps of 1 ms per step.
- **Observation**: `ego_view_rgb` (Isaac PathTracing; check_task review images use MuJoCo EGL), `observation.state` (Main 46-dim, same as the dataset; five-finger 72-dim), and `instruction`.
- **Ground truth**: read directly from the simulator.

## What an entry consists of

An entry first builds its parent task (`task_kwargs["task"]`), then specifies a condition (`task_kwargs["condition"]`).

- **Reset**: identical to the official `portable/evaluation`.
  1. Spatial randomization per seed with `SpatialRandomizer`, same configuration as upstream: robot ±0.3 m, ±20°; objects ±6 cm, ±20°.
  2. Reload the model and restore the state; apply visibility and camera overrides.
  3. Stand with SONIC for 100 ticks.
  4. Variant tasks have one extra step: while holding the standing action, wait for the scored objects to come to rest, up to 5 s, with the objects damped during the first half. This step is borrowed from dexsuite and handles objects such as fruit and sugar cubes that keep rolling or jittering.
- **Standard**: the 40 official Main tasks, judged by the official `OutcomeMonitor`. The judging rules are terminal rules v1, observed at every 2 ms physics step, consistent with the official evaluator. There are also 4 five-finger tasks. Upstream provides no judge for these 4 tasks; they are judged by `tasks/monitor.py`, with rules described below.
- **Variants**: judged by `tasks/monitor.py`.
  - Containers and surfaces both use the official judge's geometry: `outcome_physics.TOPS` are surface tops, `BASES` are container bottoms.
  - Thresholds follow the official ones: the robot does not touch the object; object speed ≤ 0.08 m/s. Placing on a surface (`on`) additionally requires angular velocity ≤ 0.25 rad/s; placing into a container (`in`) checks only translation, because sausage skewers and fruit may roll in place inside the container.
  - The final state must hold for 1 s, same as the official confirmation_s.
- **noop**: the SONIC token at the end of standing plus the hand targets at that time; the robot holds still in place.

## Variant design

The design rests on two facts:

1. The 50 demos of each task use the same instruction, the same object and the same target location (see `replay/` and the dataset's tasks.jsonl).
2. The compiled model of each environment contains the objects of all 10 tasks of that environment. For example, the H02 kitchen contains a bowl, cup, bottle, fruit, carton and pot, as well as a sink, trash bin, coffee table and dining table.

So a variant only needs to reuse the parent task's scene, reset and controller, and swap in another object or target that is already in the scene. "Not in training" in the table below means not covered by the 50 demos or by the instruction.

| split | factor | approach | example |
|---|---|---|---|
| Rebind | target_receptacle | Same object; the target is changed to one of two other TOPS/BASES in the same scene. The training target is still in the scene, and acting by habit must be judged a failure | H02 bowl → trash bin / coffee table (sink in training) |
| Rebind | object_receptacle_pairing | Two training subtasks swap their "object → target" bindings | R03: boxed product → shelf, drink → shopping basket |
| Semantic | object_category | An object category never seen in the training language, placed at the parent task's target | lemon / pear → sink (H02); odd-shaped part / thin tube → bin (I01); fish cake / fish ball / fish-cake skewer → paper tube (S01) |
| Semantic | object_description | A seen object, referred to by a description not in training (color, material, hypernym) | "white ceramic dish", "dark blue mug", "roll of adhesive" |
| Spatial | placement_left_right / near_far | Specifies the left/right half or near/far half of the target surface (relative to the robot's spawn heading; threshold 3 cm past the midline); training instructions never specify a region | cup to the left half / right half of the coffee table |
| Spatial | which_identical_object | Two visually identical candidates, distinguishable only by position; the other must stay still (keep, 3 cm) | I01 left / right sprocket; S02 middle / leftmost sausage skewer |
| Composition | subtask_chain_order | Two training subtasks chained into one episode, with order A/B swapped; in training each episode does only one thing | bowl into the sink first, then cup onto the coffee table, or the reverse |
| Motion | carry_path_side | While carrying, must pass through a 0.5×0.5 m via region 0.45 m to the left / right of the line from start to target | bowl from the table to the sink, going around on the left / on the right |
| Standard | – | 40 official Main tasks, plus 4 five-finger tasks (G1 + Wuji) | |

**Counts by axis** (number of entries, number of groups in parentheses):

### By split / factor (axis)

| split / factor | entries | accepted | failed | unchecked |
|---|---:|---:|---:|---:|
| composition / subtask_chain_order | 32 | 32 | 0 | 0 |
| motion / carry_path_side | 24 | 22 | 2 | 0 |
| rebind / object_receptacle_pairing | 2 | 2 | 0 | 0 |
| rebind / target_receptacle | 26 | 21 | 5 | 0 |
| semantic / object_category | 17 | 17 | 0 | 0 |
| semantic / object_description | 12 | 12 | 0 | 0 |
| spatial / placement_left_right | 32 | 30 | 2 | 0 |
| spatial / placement_near_far | 30 | 27 | 3 | 0 |
| spatial / which_identical_object | 14 | 14 | 0 | 0 |
| standard / - | 44 | 30 | 14 | 0 |
| **total** | **233** | **207** | **26** | **0** |

### By embodiment (end effector)

| embodiment | entries | accepted | failed | unchecked |
|---|---:|---:|---:|---:|
| g1_dex3 | 218 | 193 | 25 | 0 |
| g1_wuji | 15 | 14 | 1 | 0 |
| **total** | **233** | **207** | **26** | **0** |

### By environment (H apartment, O office, R retail, I industry, S five-finger counter)

| scene | entries | accepted | failed | unchecked |
|---|---:|---:|---:|---:|
| H | 84 | 74 | 10 | 0 |
| I | 48 | 44 | 4 | 0 |
| O | 50 | 46 | 4 | 0 |
| R | 36 | 29 | 7 | 0 |
| S | 15 | 14 | 1 | 0 |
| **total** | **233** | **207** | **26** | **0** |

Counterfactual groups: {'rebind': 14, 'semantic': 14, 'spatial': 38, 'composition': 16, 'motion': 12}; official Main tasks: 40. 233 entries in total (15 Wuji), 5 seeds each.

### End-effector (hand swap) axis

- **The Wuji five-finger hand runs and is integrated.**
  - The upstream bundles `fivefinger-cpu` and `fivefinger-render-control` provide the MJB model of G1 + Wuji (20 DoF × 2), 20 initial-state slots and the SONIC/Wuji control interface. The Main SONIC weights are reused here (same file, matching hash).
  - However, these 4 tasks (S01 oden skewer → paper tube, S02 sausage skewer → foil tray, S03 sweep paper balls into the dustpan, S04 sugar cube → coffee cup) are in a separate convenience-store counter scene; they are not Main tasks with the hand swapped.
  - So the "hand swap" here takes the form of a set of new G1+Wuji tasks: 4 Standard entries, plus Spatial / Rebind / Semantic / Composition variants on top of them.
  - Upstream has no judge for these 4 tasks (its README explicitly says no success rate is reported); success is judged by this platform's `tasks/monitor.py`. The S01 judge is looser than the original prompt: it only requires any beef-ball skewer to go into the paper tube, because the released assets do not encode which skewer is "the bottom-right one in the target grid".
- **Hand swap on Main tasks does not run.**
  - The 40 compiled Main models have only Dex3.
  - The Humanoid-Dex subset has gripper demos for 4 tasks (H05, I01, O03, R06), but upstream did not release gripper scenes or models.
  - The `g1_inspire` adapter code is in the bundle, but there is no corresponding scene.
  - So Dex3 → gripper / Inspire / Wuji cannot be done on Main, and no such entries were built.

### Not done

- Official tasks whose judging requires the robot's own state can only be solved by check_task through open-loop demo replay, and most do not reach 80% (see the acceptance table):
  - Holding in hand: H01, O03, O06, O08, R02, R01 (scanning), I05, I10.
  - Person walks through a door: I04.
  - Pushing a cart, pushing a chair: O07, I09, R10.
  - Magnetic attachment: O01.
- Motion covers only the path-side kind. Judges such as grasp location or arm height need the hand pose, which the teleport solver cannot prove, so they were not built.

## Solver (check_task) and solvability evidence

**What the solver actually does.** The vast majority of entries use the "oracle (state edit)" solver, where the robot does not take part in the manipulation:

1. The solver writes the qpos of the object's free joint directly, teleporting the object into the target geometry. The target geometry is the same one the official judge uses.
2. Doors: write the hinge angle directly. Carts: write the cart pose directly.
3. After writing, the robot only executes noop and stands in place while physics keeps running, until the object settles and passes the 1 s confirmation window. The final state is judged by the same judge.
4. During settling, the velocity of the moved object is zeroed every other step.

Only 13 official tasks are robot-executed:

- H01, O01, O03, O06, O07, O08, R01, R02, R10, I04, I05, I09, I10, all of the hold, walk-through-door or push kind, which oracle cannot construct.
- Approach: replay the official demo's 78-dim actions open-loop from that seed's layout, through SONIC and physics simulation, judged by the official judge.
- Up to 12 demos are tried per seed; the seed counts as solved if any one succeeds. The solver never edits object state during replay.

**This matches the bench's acceptance definition.**

- `docs/specs/tasks.md` §2 explicitly allows `solve` to "use expert scripts, planners, replayed modified demonstrations, or edit the simulation state directly", and states that "`solve` proves two things: the success judge can be satisfied, and different conditions of the same group can be told apart. It does not prove the robot can do it; whether the robot can do it is measured by the Pilot with real policies".
- What each platform actually does:
  - State edit (oracle): dexsuite, robolab, robocasa365, libero, robodojo.
  - Robot-executed: maniskill3 (mplib motion-planning expert, no state edits), robotwin (real robot primitives, noting "never teleport a solved state").
- So "accepted" on this platform means the same as on dexsuite/robolab: the judge is satisfiable, A/B are distinguishable, the initial scene is valid, and the reset is deterministic. It does not mean G1 can actually complete it.
- Every entry in the acceptance table is labeled with its evidence type (`tools/report.py --all`).

The oracle's specific approach:

- Placing on a surface: find a free spot within the surface that is at least 3 cm from other objects.
- Placing into a basket: boxes and bottles taller than 12 cm are laid down first (the basket is shallow).
- Narrow containers such as cups and paper tubes: rotate the skewer's long axis to vertical and drop it in from above the opening.
- Standard (official judge):
  - `in`/`on` kind: the same teleport; when there is an official placement region, place at the region center.
  - H04: open the door.
  - H05: set upright.
  - O09: wipe off the writing.
  - H10: put the box on the table, then place the doll.
  - I08: push the cart to the official push target.
  - The rest (hold / walk through door / push) use the demo replay described above (robot-executed).

## Directory layout

```
runtime.py     paths (HUMANOIDDOJO_HOME, default ~/.cache/xsteer/humanoiddojo) and module-family switching
sim.py         Main: official reset + SONIC + OutcomeMonitor, MuJoCo / Isaac rendering, get/set_state
wuji.py        five-finger S01–S04: G1 + Wuji, same control_runtime interface
spec.py        data structures for scenes / conditions / steps
scenes.py      40 official tasks + 4 five-finger tasks + all variant groups
tasks/         monitor.py (judging), solvers.py (check_task solvers)
adapter.py     unified interface; predicates.py (native:outcome, event:<step>)
variants/instruct/<split>.py
tools/         replay_demos.py (demo replay), nominal_layouts.py (Motion via regions), report.py (tables in this document), inspect_scenes.py
env/           install.sh, data download and conversion
tests/         simulator-free checks of scenes and entries
```

## Acceptance

`MUJOCO_GL=egl XSTEER_DOJO_RENDERER=mujoco python scripts/check_task.py --platform humanoiddojo`, 5 seeds per entry, five checks, solvable rate ≥ 80%.

Results take the latest run of each entry (`check/full1, rr1, fin-a, fin-b, fix1..fix4`; later runs override earlier ones).

### By split

| split | entries | accepted | failed | unchecked |
|---|---:|---:|---:|---:|
| composition | 32 | 32 | 0 | 0 |
| motion | 24 | 22 | 2 | 0 |
| rebind | 28 | 23 | 5 | 0 |
| semantic | 29 | 29 | 0 | 0 |
| spatial | 76 | 71 | 5 | 0 |
| standard | 44 | 30 | 14 | 0 |
| **total** | **233** | **207** | **26** | **0** |

### By solvability evidence

| split / evidence | entries | accepted | failed | unchecked |
|---|---:|---:|---:|---:|
| composition / oracle (state edit) | 32 | 32 | 0 | 0 |
| motion / oracle (state edit) | 24 | 22 | 2 | 0 |
| rebind / oracle (state edit) | 28 | 23 | 5 | 0 |
| semantic / oracle (state edit) | 29 | 29 | 0 | 0 |
| spatial / oracle (state edit) | 76 | 71 | 5 | 0 |
| standard / oracle (state edit) | 31 | 29 | 2 | 0 |
| standard / robot-executed (demo replay) | 13 | 1 | 12 | 0 |
| **total** | **233** | **207** | **26** | **0** |

Counterfactual groups: {'rebind': 14, 'semantic': 14, 'spatial': 38, 'composition': 16, 'motion': 12}; official Main tasks: 40

**The only robot-executed accepted entry**: `humanoiddojo-std-o07` (push chair, demo replay 4/5). The other 206 accepted entries are all proven by the oracle (state edit) solver; see the previous section for what that means.

### Failed entries and reasons

| entry | seeds solved | reason |
|---|---|---|
| humanoiddojo-hd-mo-h03-01-a | 1/5 | frying pan: the oracle-placed pan keeps rocking on its curved bottom on the dining table and the via/placement steps miss the 1 s window |
| humanoiddojo-hd-mo-h03-01-b | 2/5 | frying pan: the oracle-placed pan keeps rocking on its curved bottom on the dining table and the via/placement steps miss the 1 s window |
| humanoiddojo-hd-rb-h03-01-a | 3/5 | frying pan in the sink / trash bin: likely does not settle (pan rocking, as traced for H03 Standard) |
| humanoiddojo-hd-rb-h03-01-b | 0/5 | frying pan in the sink / trash bin: likely does not settle (pan rocking, as traced for H03 Standard) |
| humanoiddojo-hd-rb-h08-01-a | 0/5 | apple on the dining table: likely rolls off before the window is confirmed |
| humanoiddojo-hd-rb-r05-01-a | 0/5 | boxed product into the shopping basket: falls beside the basket in all seeds |
| humanoiddojo-hd-rb-s01-01-b | 0/5 | skewer lying on the sausage grill: likely rolls off the grill bars |
| humanoiddojo-hd-sp-h03-01-a | 2/5 | frying pan on one half of the dining table: still rocking (ang > 0.25 rad/s) in 2-4 of 5 seeds |
| humanoiddojo-hd-sp-h03-01-b | 1/5 | frying pan on one half of the dining table: still rocking (ang > 0.25 rad/s) in 2-4 of 5 seeds |
| humanoiddojo-hd-sp-h03-02-a | 2/5 | frying pan on one half of the dining table: still rocking (ang > 0.25 rad/s) in 2-4 of 5 seeds |
| humanoiddojo-hd-sp-h03-02-b | 1/5 | frying pan on one half of the dining table: still rocking (ang > 0.25 rad/s) in 2-4 of 5 seeds |
| humanoiddojo-hd-sp-r07-02-a | 1/5 | shopping basket on the near half of the checkout counter: likely too little room on the near half for the basket (not traced) |
| humanoiddojo-std-h01 | 1/5 | robot-executed demo replay fails (hold / walk / push task, no oracle; see replay table) |
| humanoiddojo-std-i04 | 0/5 | robot-executed demo replay fails (hold / walk / push task, no oracle; see replay table) |
| humanoiddojo-std-i05 | 0/5 | robot-executed demo replay fails (hold / walk / push task, no oracle; see replay table) |
| humanoiddojo-std-i09 | 0/5 | robot-executed demo replay fails (hold / walk / push task, no oracle; see replay table) |
| humanoiddojo-std-i10 | 1/5 | robot-executed demo replay fails (hold / walk / push task, no oracle; see replay table) |
| humanoiddojo-std-o01 | 1/5 | robot-executed demo replay fails (hold / walk / push task, no oracle; see replay table) |
| humanoiddojo-std-o03 | 0/5 | robot-executed demo replay fails (hold / walk / push task, no oracle; see replay table) |
| humanoiddojo-std-o06 | 0/5 | robot-executed demo replay fails (hold / walk / push task, no oracle; see replay table) |
| humanoiddojo-std-o08 | 0/5 | robot-executed demo replay fails (hold / walk / push task, no oracle; see replay table) |
| humanoiddojo-std-r01 | 0/5 | robot-executed demo replay fails (hold / walk / push task, no oracle; see replay table) |
| humanoiddojo-std-r02 | 3/5 | robot-executed demo replay, 3/5 seeds (official task needs the item held) |
| humanoiddojo-std-r06 | 0/5 | oracle: native rule no_prohibited_neighbor_drop fails; a neighbour product is always disturbed |
| humanoiddojo-std-r07 | 1/5 | oracle: 1/5 seeds; not traced (latest run used the pre-fix solver) |
| humanoiddojo-std-r10 | 0/5 | robot-executed demo replay fails (hold / walk / push task, no oracle; see replay table) |

### Every entry

| entry | split | solvability evidence | check_task | seeds solved |
|---|---|---|---|---|
| humanoiddojo-hd-co-h01-01-a | composition | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-co-h01-01-b | composition | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-co-h02-01-a | composition | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-co-h02-01-b | composition | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-co-h02-02-a | composition | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-co-h02-02-b | composition | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-co-h07-01-a | composition | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-co-h07-01-b | composition | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-co-h07-02-a | composition | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-co-h07-02-b | composition | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-co-h08-01-a | composition | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-co-h08-01-b | composition | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-co-h09-01-a | composition | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-co-h09-01-b | composition | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-co-i01-01-a | composition | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-co-i01-01-b | composition | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-co-i02-01-a | composition | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-co-i02-01-b | composition | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-co-i03-01-a | composition | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-co-i03-01-b | composition | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-co-o02-01-a | composition | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-co-o02-01-b | composition | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-co-o03-01-a | composition | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-co-o03-01-b | composition | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-co-o05-01-a | composition | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-co-o05-01-b | composition | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-co-r02-01-a | composition | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-co-r02-01-b | composition | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-co-r03-01-a | composition | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-co-r03-01-b | composition | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-co-s02-01-a | composition | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-co-s02-01-b | composition | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-mo-h02-01-a | motion | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-mo-h02-01-b | motion | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-mo-h03-01-a | motion | oracle (state edit) | failed | 1/5 |
| humanoiddojo-hd-mo-h03-01-b | motion | oracle (state edit) | failed | 2/5 |
| humanoiddojo-hd-mo-h07-01-a | motion | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-mo-h07-01-b | motion | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-mo-h08-01-a | motion | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-mo-h08-01-b | motion | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-mo-h09-01-a | motion | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-mo-h09-01-b | motion | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-mo-i01-01-a | motion | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-mo-i01-01-b | motion | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-mo-i02-01-a | motion | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-mo-i02-01-b | motion | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-mo-i03-01-a | motion | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-mo-i03-01-b | motion | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-mo-o02-01-a | motion | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-mo-o02-01-b | motion | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-mo-o05-01-a | motion | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-mo-o05-01-b | motion | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-mo-o10-01-a | motion | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-mo-o10-01-b | motion | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-mo-r03-01-a | motion | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-mo-r03-01-b | motion | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-rb-h01-01-a | rebind | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-rb-h01-01-b | rebind | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-rb-h02-01-a | rebind | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-rb-h02-01-b | rebind | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-rb-h03-01-a | rebind | oracle (state edit) | failed | 3/5 |
| humanoiddojo-hd-rb-h03-01-b | rebind | oracle (state edit) | failed | 0/5 |
| humanoiddojo-hd-rb-h07-01-a | rebind | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-rb-h07-01-b | rebind | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-rb-h08-01-a | rebind | oracle (state edit) | failed | 0/5 |
| humanoiddojo-hd-rb-h08-01-b | rebind | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-rb-h09-01-a | rebind | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-rb-h09-01-b | rebind | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-rb-i05-01-a | rebind | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-rb-i05-01-b | rebind | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-rb-o02-01-a | rebind | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-rb-o02-01-b | rebind | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-rb-o04-01-a | rebind | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-rb-o04-01-b | rebind | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-rb-o05-01-a | rebind | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-rb-o05-01-b | rebind | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-rb-o10-01-a | rebind | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-rb-o10-01-b | rebind | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-rb-r03-01-a | rebind | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-rb-r03-01-b | rebind | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-rb-r05-01-a | rebind | oracle (state edit) | failed | 0/5 |
| humanoiddojo-hd-rb-r05-01-b | rebind | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-rb-s01-01-a | rebind | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-rb-s01-01-b | rebind | oracle (state edit) | failed | 0/5 |
| humanoiddojo-hd-s01 | standard | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-s02 | standard | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-s03 | standard | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-s04 | standard | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-se-h02-01-a | semantic | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-se-h02-01-b | semantic | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-se-h02-02-a | semantic | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-se-h02-02-b | semantic | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-se-h02-03-a | semantic | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-se-h02-03-b | semantic | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-se-h07-01-a | semantic | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-se-h07-01-b | semantic | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-se-h08-01-a | semantic | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-se-h08-01-b | semantic | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-se-h08-02-a | semantic | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-se-h08-02-b | semantic | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-se-h09-01-a | semantic | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-se-h09-01-b | semantic | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-se-i01-01-a | semantic | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-se-i01-01-b | semantic | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-se-i02-01-a | semantic | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-se-i02-01-b | semantic | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-se-i03-01-a | semantic | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-se-i03-01-b | semantic | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-se-o02-01-a | semantic | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-se-o02-01-b | semantic | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-se-o03-01-a | semantic | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-se-o03-01-b | semantic | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-se-r03-01-a | semantic | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-se-r03-01-b | semantic | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-se-s01-01-a | semantic | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-se-s01-01-b | semantic | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-se-s01-01-c | semantic | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-sp-h01-01-a | spatial | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-sp-h01-01-b | spatial | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-sp-h01-02-a | spatial | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-sp-h01-02-b | spatial | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-sp-h02-01-a | spatial | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-sp-h02-01-b | spatial | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-sp-h02-02-a | spatial | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-sp-h02-02-b | spatial | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-sp-h03-01-a | spatial | oracle (state edit) | failed | 2/5 |
| humanoiddojo-hd-sp-h03-01-b | spatial | oracle (state edit) | failed | 1/5 |
| humanoiddojo-hd-sp-h03-02-a | spatial | oracle (state edit) | failed | 2/5 |
| humanoiddojo-hd-sp-h03-02-b | spatial | oracle (state edit) | failed | 1/5 |
| humanoiddojo-hd-sp-h06-01-a | spatial | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-sp-h06-01-b | spatial | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-sp-h06-02-a | spatial | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-sp-h06-02-b | spatial | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-sp-h07-01-a | spatial | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-sp-h07-01-b | spatial | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-sp-h07-02-a | spatial | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-sp-h07-02-b | spatial | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-sp-h09-01-a | spatial | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-sp-h09-01-b | spatial | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-sp-h09-02-a | spatial | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-sp-h09-02-b | spatial | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-sp-i01-01-a | spatial | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-sp-i01-01-b | spatial | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-sp-i01-02-a | spatial | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-sp-i01-02-b | spatial | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-sp-i02-01-a | spatial | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-sp-i02-01-b | spatial | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-sp-i03-01-a | spatial | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-sp-i03-01-b | spatial | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-sp-i03-02-a | spatial | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-sp-i03-02-b | spatial | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-sp-i06-01-a | spatial | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-sp-i06-01-b | spatial | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-sp-i06-02-a | spatial | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-sp-i06-02-b | spatial | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-sp-i07-01-a | spatial | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-sp-i07-01-b | spatial | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-sp-i07-02-a | spatial | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-sp-i07-02-b | spatial | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-sp-o02-01-a | spatial | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-sp-o02-01-b | spatial | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-sp-o02-02-a | spatial | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-sp-o02-02-b | spatial | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-sp-o04-01-a | spatial | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-sp-o04-01-b | spatial | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-sp-o04-02-a | spatial | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-sp-o04-02-b | spatial | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-sp-o05-01-a | spatial | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-sp-o05-01-b | spatial | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-sp-o05-02-a | spatial | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-sp-o05-02-b | spatial | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-sp-o10-01-a | spatial | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-sp-o10-01-b | spatial | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-sp-o10-02-a | spatial | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-sp-o10-02-b | spatial | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-sp-r05-01-a | spatial | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-sp-r05-01-b | spatial | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-sp-r05-02-a | spatial | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-sp-r05-02-b | spatial | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-sp-r07-01-a | spatial | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-sp-r07-01-b | spatial | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-sp-r07-02-a | spatial | oracle (state edit) | failed | 1/5 |
| humanoiddojo-hd-sp-r07-02-b | spatial | oracle (state edit) | accepted | 4/5 |
| humanoiddojo-hd-sp-r08-01-a | spatial | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-sp-r08-01-b | spatial | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-sp-r08-02-a | spatial | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-sp-r08-02-b | spatial | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-sp-r09-01-a | spatial | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-sp-r09-01-b | spatial | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-sp-s02-01-a | spatial | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-sp-s02-01-b | spatial | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-sp-s02-02-a | spatial | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-hd-sp-s02-02-b | spatial | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-std-h01 | standard | robot-executed (demo replay) | failed | 1/5 |
| humanoiddojo-std-h02 | standard | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-std-h03 | standard | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-std-h04 | standard | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-std-h05 | standard | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-std-h06 | standard | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-std-h07 | standard | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-std-h08 | standard | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-std-h09 | standard | oracle (state edit) | accepted | 4/5 |
| humanoiddojo-std-h10 | standard | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-std-i01 | standard | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-std-i02 | standard | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-std-i03 | standard | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-std-i04 | standard | robot-executed (demo replay) | failed | 0/5 |
| humanoiddojo-std-i05 | standard | robot-executed (demo replay) | failed | 0/5 |
| humanoiddojo-std-i06 | standard | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-std-i07 | standard | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-std-i08 | standard | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-std-i09 | standard | robot-executed (demo replay) | failed | 0/5 |
| humanoiddojo-std-i10 | standard | robot-executed (demo replay) | failed | 1/5 |
| humanoiddojo-std-o01 | standard | robot-executed (demo replay) | failed | 1/5 |
| humanoiddojo-std-o02 | standard | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-std-o03 | standard | robot-executed (demo replay) | failed | 0/5 |
| humanoiddojo-std-o04 | standard | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-std-o05 | standard | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-std-o06 | standard | robot-executed (demo replay) | failed | 0/5 |
| humanoiddojo-std-o07 | standard | robot-executed (demo replay) | accepted | 4/5 |
| humanoiddojo-std-o08 | standard | robot-executed (demo replay) | failed | 0/5 |
| humanoiddojo-std-o09 | standard | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-std-o10 | standard | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-std-r01 | standard | robot-executed (demo replay) | failed | 0/5 |
| humanoiddojo-std-r02 | standard | robot-executed (demo replay) | failed | 3/5 |
| humanoiddojo-std-r03 | standard | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-std-r04 | standard | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-std-r05 | standard | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-std-r06 | standard | oracle (state edit) | failed | 0/5 |
| humanoiddojo-std-r07 | standard | oracle (state edit) | failed | 1/5 |
| humanoiddojo-std-r08 | standard | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-std-r09 | standard | oracle (state edit) | accepted | 5/5 |
| humanoiddojo-std-r10 | standard | robot-executed (demo replay) | failed | 0/5 |
