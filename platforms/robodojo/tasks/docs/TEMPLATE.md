# New Task Documentation Template

For each task, create `tasks/docs/<task_id>/README.md` and `VALIDATION.md`. Fill in the sections below,
and delete sections that do not apply or state explicitly "not done, and why"; do not copy the first task's objects, thresholds, seeds, or pass rates verbatim.
Examples: [task card](classify_objects_semantic/README.md), [validation record](classify_objects_semantic/VALIDATION.md).

## README.md: Task Card

### Identity and Scope

| Field | What to fill in |
|---|---|
| task / base_task | New task ID / official base task |
| track / split | Track and the confirmed perturbation category |
| entry_id / counterfactual_group | All condition entries and the mutually exclusive group |
| Perturbation factor | What alone changes; what A/B keep in common |
| seed / layout source | Pilot or held-out; fixed mapping, source revision, original digest |
| reset changes | Object position / count / container changes; or state explicitly that the initial state is unchanged; how history is cleared |
| solve type | Expert actions / planning / replay / state fixture; what it actually proves |

### Instructions, Scene, and Success Check

- List the actual asset categories, public names, labels, counts, and target containers; cite variants / suite for the official instruction text.
- State the A/B success conditions, the allowed degrees of freedom, whether acting early is a violation, and whether the final state must be maintained.
- For temporal tasks, explain when sampling happens, how events are recorded, whether queries are read-only, and how the current goal is preserved when history is restored.
- Geometry / release / velocity / duration thresholds must have units; record whether ground-truth contact or a geometric proxy is used, and its limitations.
- List at least one positive example, a negative example after changing the goal, and key negative examples that this design might wrongly pass.
- Explain how the base task's short instruction, detailed instruction, reference_plan, and final success check stay consistent.

### Deliverables and Reproduction

List the task files, registration, variants, required predicates, and tests; when layouts / assets change, list the source manifest.
Link the shared environment instructions, and give this task's exact checker entry IDs, output directory, and required negative-example commands.
Reuse the shared installation and adapter instead of copying the whole documentation set; generate the suite rather than editing JSON by hand.

## VALIDATION.md: Validation Record

### Version, Environment, and Scope

Date, machine / GPU, Python / Isaac version, XSteer commit or baseline + working-tree digest, RoboDojo commit,
asset revision. Distinguish committed SHAs from uncommitted working trees; keep SHA-256 of the final source and artifacts.

### Official Task Check

| entry | seed list | solved | failures | reset / noop | counterfactual |
|---|---|---|---|---|---|
| One row per entry | List each seed | Measured value | As reported | As reported | Direction and measured result |

Record the commands actually executed, give the locations of `summary.json` and `review.jpg`, and the conclusion from viewing the image.
The five official checks are: buildable, non-trivial, solvable (at least 80% of seeds), distinguishable, review image.

### Task Negative Examples and Observations

State the construction, the expectation, and the actual result. Report only CPU / physics checks that were actually run; keep the two separate.
When image comparison is needed, state whether it is a same-buffer handoff or an independent trajectory, the difference metric, and the scope of manual image review.
Label videos `robot_rollout` or `predicate_fixture_NOT_robot`; do not present them as successful robot demonstrations.

### Quick Checks, Evidence, and Limitations

- Ruff / pytest commands, measured results, and skip reasons; do not report local results as remote CI passing.
- Suite count and the seeds of each entry; layout and asset integrity.
- Final evidence archive location and manifest; before release, state truthfully that it is local and not uploaded.
- State separately whether real-robot reachability, policy pilot, OOD validity, held-out, and annotation were done / not done.
- Pitfalls specific to this task; add reusable lessons to the platform TASK_WORKFLOW instead of copying them into every task.

## Pre-Submission Checklist

- [ ] Task ID, category, and prompt match the user's final confirmation.
- [ ] Code, variants, and the generated suite match the validated version.
- [ ] The task owns its single success check; the shared adapter contains no task-name branches.
- [ ] Official checks and required negative examples pass; the review image has been viewed; the evidence scope is not overstated.
- [ ] Only final evidence is archived, with versions, commands, and digests kept; no credentials, large asset files, or local machine configuration enter Git.
- [ ] Write the description following the root PR template; when shared files are also modified, state the reason and the review scope.
- [ ] Decide whether to push based on current authorization; finishing local cleanup does not mean release is authorized.
