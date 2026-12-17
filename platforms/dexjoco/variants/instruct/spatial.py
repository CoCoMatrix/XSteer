"""Spatial variants using the same scene for both instructions in each pair."""

import json
from pathlib import Path

from xsteer.schema.suite import PlanStep, SuiteEntry


def build():
    catalog = json.loads((Path(__file__).parents[2] / "design_catalog.json").read_text())
    configs = {
        "DP-SP-01": (
            "GlassesRegion",
            "case_region",
            "fold_and_place",
            "Solver results: reports/check_task_final.json.",
        ),
        "DP-SP-02": (
            "TwoPlants",
            "plant_side",
            "water_selected",
            "Solver results: reports/check_task_final.json.",
        ),
    }
    return [
        SuiteEntry(
            entry_id=f"{design['id']}-{condition['id']}",
            platform="dexjoco",
            track="instruct",
            split="spatial",
            base_task=design["base_task"],
            task=configs[design["id"]][0],
            task_kwargs={"condition": condition["id"]},
            factor=configs[design["id"]][1],
            seeds=[0, 1, 2, 3, 4],
            instruction=condition["instruction"],
            counterfactual_group=design["id"],
            reference_plan=[PlanStep(subtask=configs[design["id"]][2], predicate="native_success")],
            notes=configs[design["id"]][3],
        )
        for design in catalog
        if design["id"] in configs
        for condition in design["conditions"]
    ]
