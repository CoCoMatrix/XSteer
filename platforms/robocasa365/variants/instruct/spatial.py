"""Example Instruct/Spatial variant: two identical mugs; pick the left one or the right one.

Both entries share a counterfactual group and the same seeds, so pair-solved can be computed.
"""

from __future__ import annotations

from platforms.robocasa365.wording import retract
from xsteer.schema.suite import PlanStep, Split, SuiteEntry, Track

from ._proposals import placement_entries

SEEDS = [0, 1, 2, 3, 4]


def build() -> list[SuiteEntry]:
    entries = []
    for side in ("left", "right"):
        mug = f"mug_{side}"
        entries.append(
            SuiteEntry(
                entry_id=f"robocasa365-spatial-{side}-mug",
                platform="robocasa365",
                track=Track.INSTRUCT,
                split=Split.SPATIAL,
                base_task="PickPlaceCounterToCabinet",
                task="TwoMugsToCabinet",
                task_kwargs={"side": side},
                factor=f"two_identical_mugs_pick_{side}",
                factor_tags=["multi_instance", f"relation:{side}"],
                acceptance="accepted",
                seeds=SEEDS,
                instruction=retract(f"Put the {side} mug in the cabinet.", "mug"),
                counterfactual_group="robocasa365-two-mugs",
                reference_plan=[
                    PlanStep(subtask=f"pick the {side} mug", target_ids=[mug], predicate="grasped"),
                    PlanStep(
                        subtask="place it in the cabinet",
                        target_ids=[mug],
                        region="cabinet",
                        predicate="target_in_cabinet",
                    ),
                ],
            )
        )
    return entries + placement_entries(
        "spatial",
        {
            "PickPlaceCounterToCabinet_spatial_two_mugs_left_right": ("left", "right"),
            "PickPlaceCounterToCabinet_spatial_three_bowls_middle": ("middle", "leftmost"),
            "PickPlaceSinkToCounter_spatial_two_apples_front_back": ("near", "far"),
            "PickPlaceDrawerToCounter_spatial_two_spoons_left_right": ("left", "right"),
            "PickPlaceSinkToCounter_spatial_unnamed_counter_region": ("between", "left_of"),
        },
        accepted=True,
    )
