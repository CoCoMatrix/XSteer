"""Four native-task compositions, each with two mutually exclusive orders."""

from platforms.robotwin.tasks.catalog import HELDOUT_TASKS
from platforms.robotwin.tasks.composition_catalog import COMPOSITIONS, ORDERS
from xsteer.schema.suite import PlanStep, SuiteEntry


def build():
    result = []
    for task_id, name, mothers, phrases in COMPOSITIONS:
        for condition, order in ORDERS.items():
            instruction = (
                "First, "
                + phrases[order[0]]
                + "; then "
                + phrases[order[1]]
                + "; finally "
                + phrases[order[2]]
                + ". Complete each operation before starting the next, and do not touch "
                "the objects of a later operation early. Fully open both grippers after "
                "each operation, and leave every placed object where it is until the end."
            )
            result.append(
                SuiteEntry(
                    entry_id=task_id + ("-B" if condition == "B" else ""),
                    platform="robotwin",
                    track="instruct",
                    split="composition",
                    base_task=mothers[0],
                    task="Composition_" + name,
                    task_kwargs={"condition": condition, "step_budget": 4500},
                    factor="subtask_sequence",
                    factor_tags=[name, condition],
                    seeds=[100000, 100001],
                    instruction=instruction,
                    counterfactual_group=task_id,
                    heldout_tasks=list(HELDOUT_TASKS),
                    acceptance="accepted",
                    reference_plan=[
                        PlanStep(subtask=phrases[i], predicate="composition_stage_" + str(i))
                        for i in order
                    ],
                    notes="native segments="
                    + ",".join(mothers)
                    + "; same initial scene for both orders; events sampled from physics; "
                    "accepted after main-side review 2026-11-24; excluded from D0",
                )
            )
    return result
