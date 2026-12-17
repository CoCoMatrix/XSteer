from xsteer.schema.suite import PlanStep, Split, SuiteEntry, Track

from ._candidates import entries


def build():
    return [
        SuiteEntry(
            entry_id=f"libero-spatial-001-{side}",
            platform="libero",
            track=Track.INSTRUCT,
            split=Split.SPATIAL,
            base_task="pick_up_the_black_bowl_from_table_center_and_place_it_on_the_plate",
            task="XSteerTwoBowls",
            task_kwargs={"side": side},
            factor="initial left/right bowl selection",
            factor_tags=["multi_instance"],
            seeds=[71, 347, 501, 502, 503],
            counterfactual_group="libero-spatial-001",
            instruction=(
                f"Place the {side} black bowl on the plate, centered on it (its center within "
                "about 3 cm of the plate's center); left and right refer to the initial "
                "agentview image."
            ),
            reference_plan=[
                PlanStep(
                    subtask=f"Place the {side} bowl on the plate",
                    target_ids=["akita_black_bowl_1" if side == "left" else "akita_black_bowl_2"],
                    region="plate_1",
                    predicate="selected_bowl_on_plate",
                )
            ],
            acceptance="accepted",  # accepted by main on 2026-11-23
        )
        for side in ("left", "right")
    ] + entries("Spatial")
