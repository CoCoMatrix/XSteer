"""Six single-object category replacements; no artificial Language B."""

from platforms.robotwin.tasks.catalog import ASSET_VERSION, HELDOUT_TASKS, TASKS, UPSTREAM_COMMIT
from xsteer.schema.suite import PlanStep, SuiteEntry

STEP_BUDGETS = {
    "handover_block": 800,
    "place_can_basket": 700,
    "place_bread_skillet": 500,
    "move_stapler_pad": 400,
    "move_can_pot": 400,
    "place_object_basket": 700,
}


# Accepted by main on 2026-11-22: check_task green on both registered seeds and the
# review image read against the instruction. Entries added later start as candidates.
ACCEPTED = {f"RT-SEM-{i:03}" for i in range(1, 7)}


def build():
    return [
        SuiteEntry(
            entry_id=task_id,
            platform="robotwin",
            track="instruct",
            split="semantic",
            base_task=mother,
            task="Semantic_" + category,
            task_kwargs={"step_budget": STEP_BUDGETS[mother]},
            factor="object_category",
            factor_tags=[category, family],
            seeds=[100000, 100001],
            instruction=instruction,
            reference_plan=[
                PlanStep(
                    subtask="complete native manipulation sequence",
                    target_ids=[category],
                    predicate="semantic_success",
                )
            ],
            heldout_tasks=list(HELDOUT_TASKS),
            acceptance="accepted" if task_id in ACCEPTED else "candidate",
            notes=f"upstream={UPSTREAM_COMMIT}; assets={ASSET_VERSION}; "
            "development seeds, not frozen; "
            "actual D0 vocabulary/clutter audit pending",
        )
        for task_id, mother, attr, category, instruction, family in TASKS
    ]
