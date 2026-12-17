"""Construct Instruct entries from proposal metadata without importing the simulator."""

from platforms.robocasa365.proposal_catalog import PROPOSALS
from platforms.robocasa365.wording import retract
from xsteer.schema.suite import PlanStep, SuiteEntry


def placement_entries(split, options, accepted=False):
    """Build one entry per choice; ``accepted`` marks a split main has reviewed."""
    entries = []
    for name, choices in options.items():
        row = PROPOSALS[name]
        for i, choice in enumerate(choices):
            entries.append(
                SuiteEntry(
                    entry_id=f"robocasa365-{name}-{choice}",
                    platform="robocasa365",
                    track="instruct",
                    split=split,
                    base_task=row["mother"],
                    task=name,
                    task_kwargs={
                        "layout_and_style_ids": [(1, 1)],
                        **({"choice": choice} if len(choices) > 1 else {}),
                    },
                    factor=row["scene"],
                    factor_tags=["candidate"],
                    acceptance="accepted" if accepted else "candidate",
                    seeds=[0, 1, 2, 3, 4],
                    instruction=retract(
                        row["instruction_a" if i == 0 else "instruction_b"].split("（")[0]
                    ),
                    counterfactual_group=name if len(choices) > 1 else None,
                    reference_plan=[
                        PlanStep(
                            subtask="Complete the requested placement",
                            predicate="environment_success",
                        )
                    ],
                )
            )
    return entries
