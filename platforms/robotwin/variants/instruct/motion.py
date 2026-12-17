"""Motion scene variants: mirrors are different scenes, never Language B pairs."""

from platforms.robotwin.tasks.catalog import HELDOUT_TASKS, UPSTREAM_COMMIT
from platforms.robotwin.tasks.motion_catalog import IMPLEMENTED, MOTION
from xsteer.schema.suite import PlanStep, SuiteEntry


def build():
    result = []
    for task_id, mother, primitive, variants, instructions in MOTION:
        if task_id not in IMPLEMENTED:
            continue
        controls = "direct,open,open-direct"
        if mother in ("stamp_seal", "turn_switch"):
            controls += ",alternative"
        for i, (variant, instruction) in enumerate(zip(variants, instructions, strict=True)):
            result.append(
                SuiteEntry(
                    entry_id=task_id + ("-mirror" if i else ""),
                    platform="robotwin",
                    track="instruct",
                    split="motion",
                    base_task=mother,
                    task="Motion_" + mother,
                    task_kwargs={"variant": variant, "step_budget": 1500},
                    factor="motion_" + primitive,
                    factor_tags=[primitive, variant],
                    seeds=[100000, 100001],
                    instruction=instruction,
                    reference_plan=[
                        PlanStep(
                            subtask="complete the constrained motion", predicate="motion_success"
                        )
                    ],
                    heldout_tasks=list(HELDOUT_TASKS),
                    acceptance="accepted",  # all registered designs passed review 2026-11-23
                    notes=f"task_id={task_id}; motion_primitive={primitive}; "
                    f"constraint_variant={variant}; control_variant={controls}; "
                    f"upstream={UPSTREAM_COMMIT}; assets=tasks/upstream.lock.json; "
                    "oracle=platforms.robotwin.tasks.solve; "
                    "checker=MotionEvidence.result; "
                    "mirrors are different scenes, not language counterfactuals; "
                    "accepted after main-side review 2026-11-23; "
                    "excluded from D0",
                )
            )
    return result
