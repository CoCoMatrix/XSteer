# Instruct Track Spec

## Split

| Split | Definition (relative to training data) | Why pure language fails |
|---|---|---|
| `standard` | Official tasks with training trajectories | It does not; serves as the zero-effect control |
| `semantic` | The target's category or attribute word is not in the training language, and it is the only one of its category in the scene | S1 does not understand the word |
| `spatial` | ≥2 same-category candidates must be distinguished by position, ordinal or attribute; or an unnamed placement region (within the training placement range) | Weak relational grounding; pulled by habit |
| `rebind` | Both object and target have been seen, but "object → target" contradicts the training habit | S1 does not listen and follows habit |
| `motion` | The target is unique, but the default motion cannot succeed; each entry is annotated with the required primitives | Hard to say "how to move" |
| `composition` | A new order or long chain of ≥2 seen subtasks | Long-horizon following (null hypothesis = product of per-step success rates) |
| `novel` | The platform's official unseen tasks, all kept | S1 has never seen them |
| `switch` (P1) | Instruction changed mid-execution | S1's commitment bias |
| Unranked | `novel_skill`, `clutter`, `position`, `visual`, `manner_probe` | — |

## Construction rules
- Each variant changes only one factor and uses the same seeds as its Standard mother task.
- pick + place counts as 2 subtasks.
- Assignment order: Standard → Novel → the rest by residual. Entries that fall into two categories at once are not built.
- In Motion, for each of the three entry types grasp location, trajectory and arm, each platform has at least 3 tasks per type, exempt from pilot pruning. On the first frame of the subtask, draw one box, one endpoint and one trajectory of 2 to 9 points. Where the trajectory intersects the box is the grasp location; the gripper from which the trajectory starts determines the arm.
