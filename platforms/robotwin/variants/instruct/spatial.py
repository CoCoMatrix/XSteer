"""Four logical tasks, each represented by two mutually exclusive conditions.

The two ranking families moved to Rebind: their order is fixed by the mother's
native predicate, so naming it is not a spatial referent. See variants/instruct/rebind.py.
"""

from platforms.robotwin.tasks.catalog import HELDOUT_TASKS, UPSTREAM_COMMIT
from platforms.robotwin.tasks.pair_catalog import SPATIAL
from xsteer.schema.suite import PlanStep, SuiteEntry

STEP_BUDGETS = {
    "cup_selection": 500,
    "pad_selection": 400,
    "front_back": 400,
    "stack_beside": 800,
}


# Accepted by main on 2026-11-22: check_task green on both registered seeds and the
# review image read against the instruction. Entries added later start as candidates.
ACCEPTED = {f"RT-SPA-{i:03}{s}" for i in range(1, 5) for s in ("", "-B")}


def build():
    entries = []
    for i, (mother, category, a, b) in enumerate(SPATIAL, 1):
        task_id = f"RT-SPA-{i:03}"
        for condition, instruction in (("A", a), ("B", b)):
            entry_id = task_id if condition == "A" else task_id + "-B"
            entries.append(
                SuiteEntry(
                    entry_id=entry_id,
                    platform="robotwin",
                    track="instruct",
                    split="spatial",
                    base_task=mother,
                    task="Spatial_" + category,
                    task_kwargs={"condition": condition, "step_budget": STEP_BUDGETS[category]},
                    factor="spatial_relation",
                    factor_tags=[category],
                    seeds=[100000, 100001],
                    instruction=instruction,
                    counterfactual_group=task_id,
                    reference_plan=[
                        PlanStep(
                            subtask="satisfy instructed spatial relation",
                            predicate="paired_success",
                        )
                    ],
                    heldout_tasks=list(HELDOUT_TASKS),
                    acceptance="accepted" if entry_id in ACCEPTED else "candidate",
                    notes=f"upstream={UPSTREAM_COMMIT}; robot frame: +x right, +y away; "
                    "four logical tasks, eight conditions; development seeds not frozen",
                )
            )
    return entries
