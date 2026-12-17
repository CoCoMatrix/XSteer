"""Two instruction orders for each shared fixture configuration."""

from platforms.robocasa365.proposal_catalog import COMPOSITION, COMPOSITION_BASE_TASKS, PROPOSALS
from xsteer.schema.suite import PlanStep, SuiteEntry


def build():
    return [
        SuiteEntry(
            entry_id=f"robocasa365-{name}-{variant}",
            platform="robocasa365",
            track="instruct",
            split="composition",
            base_task=COMPOSITION_BASE_TASKS[name],
            task=name,
            task_kwargs={"variant": variant, "layout_and_style_ids": [(1, 1)]},
            factor=PROPOSALS[name]["scene"],
            factor_tags=["candidate"],
            acceptance="accepted",
            seeds=[0, 1, 2, 3, 4],
            instruction=PROPOSALS[name][f"instruction_{variant.lower()}"],
            counterfactual_group=name,
            reference_plan=[
                PlanStep(subtask=event, predicate="sequence_" + event) for event in order
            ],
        )
        for name, orders in COMPOSITION.items()
        for variant, order in zip(("A", "B"), orders, strict=True)
    ]
