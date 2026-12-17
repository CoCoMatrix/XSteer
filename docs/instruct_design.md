# Instruct task design guidelines

The idea behind the Instruct track: for each reason why "a language-only interface loses information," carve out a separate split.
So every split tests a hypothesis of the same form: language alone fails at X, and a richer interface
(points, boxes, trajectories, arm choice) recovers it.

This page defines what each split tests and what makes an entry well-formed. For the split list and scoring see
[Instruct](specs/instruct.md); for how to write and accept new tasks see [New task conventions](specs/tasks.md).

| split | Where language alone loses information | Basic entry form |
|---|---|---|
| Semantic | The way the instruction refers to the target never appears in the training language | Single entry; ignoring the instruction and acting by habit must fail |
| Spatial | A degree of freedom that varies in training must be pinned down by reference | Swap the spatial relation in the same scene to get mutually exclusive counterfactual conditions, scored per group |
| Rebind | The required binding is the opposite of the habit fixed in training | Objects, targets and actions are all seen; only the binding is reversed, and it is equally feasible |
| Motion | Scene conditions make the default motion from training infeasible | Target is unique and seen; the motion must change |
| Composition | The subtask sequence is not a subsequence of any training task | A new chain of ≥2 seen subtasks, with the instruction listing each step |

## Semantic

Tests the system's understanding and following of new instructions. The way the instruction refers to the target never appears in the training language; it can be a new object category
or a new description of a seen object. Ignoring the instruction and acting by habit must result in failure.

Note: whether a Semantic entry can block rote memorization depends on the diversity of the platform's training data, not only on the instruction itself.
Therefore, before designing Semantic entries, each platform first states whether the parent task's behavior is fixed in the training data (order, target, object set),
and on that basis explains how the entries avoid rote memorization.

## Spatial

Uses a spatial-relation reference to pin down a degree of freedom of the task that varies in training (interaction object, destination, order, placement or division of labor).
Swapping the spatial relation in the same scene gives mutually exclusive counterfactual conditions, scored per group.

## Rebind

The objects, targets and actions in the instruction have all been seen in training, but the required binding (object-to-target pairing, assignment of multiple objects, execution order,
final-state relation) is the opposite of the habit fixed in training, and is equally feasible.

## Motion

The instruction states only the goal; the goal is unique and seen in training. But because of scene conditions (object pose, obstacles, reachability, etc.),
the default motion from training cannot complete it, and the motion must change. The required motion is composed of primitives seen in training, only with different parameters.

## Composition

A new chain of ≥2 subtasks seen in training, where the subtask sequence is not a subsequence of any training task.
Each subtask itself, including objects, actions and targets, has been seen in training. The instruction lists each subtask step by step.

### Construction (default)

Start from a training task, keep its scene and initial state, and append other subtasks seen in training. For each appended step,
its preconditions are satisfied by the end state of the previous step, and the objects and fixtures involved are already in the scene or need only minor additions.
Subtasks from different tasks can also be chained in a merged scene.

### Entry requirements

1. The chain itself is new; one that only reorders an existing task goes to Spatial or Rebind, depending on what determines the order.
2. Prefer chains with dependencies between subtasks; scoring uses the final state, and success requires all steps to be completed.
3. The reference success rate is the product of the success rates of each subtask executed alone; report the difference between the actual and reference success rates.
4. Report by chain-length bucket: 2 steps, 3 steps, 4 or more steps (pick and place count as 2 steps).

## To be added

Design requirements for the Standard and Novel splits are not yet written on this page.
