"""Example Instruct/Spatial variant: two identical mugs; pick the left one or the right one.

Both entries share a counterfactual group and the same seeds, so pair-solved can be computed.
"""

from __future__ import annotations

from xsteer.schema.suite import PlanStep, Split, SuiteEntry, Track

SEEDS = [2000, 2001]


def build() -> list[SuiteEntry]:
    entries = []
    for side in ("left", "right"):
        mug = f"mug_{side}"
        entries.append(
            SuiteEntry(
                entry_id=f"template-spatial-{side}-mug",
                platform="_template",
                track=Track.INSTRUCT,
                split=Split.SPATIAL,
                base_task="PickPlaceMugToCabinet",
                task="TwoMugs",
                task_kwargs={"side": side},
                factor=f"two_identical_mugs_pick_{side}",
                factor_tags=["multi_instance", f"relation:{side}"],
                seeds=SEEDS,
                instruction=f"put the {side} mug in the cabinet",
                counterfactual_group="template-two-mugs",
                reference_plan=[
                    PlanStep(subtask=f"pick the {side} mug", target_ids=[mug], predicate="grasped"),
                    PlanStep(
                        subtask="place it in the cabinet",
                        target_ids=[mug],
                        region="cabinet",
                        predicate=f"{side}_mug_in_cabinet",
                    ),
                ],
            )
        )
    return entries
