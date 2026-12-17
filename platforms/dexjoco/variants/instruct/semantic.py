"""Identical packages selected by visible pattern in a shared scene."""

import json
from pathlib import Path

from xsteer.schema.suite import PlanStep, SuiteEntry


def build():
    catalog = json.loads((Path(__file__).parents[2] / "design_catalog.json").read_text())
    design = next(item for item in catalog if item["id"] == "DP-SE-01")
    return [
        SuiteEntry(
            entry_id=f"DP-SE-01-{condition['id']}",
            platform="dexjoco",
            track="instruct",
            split="semantic",
            base_task="pick_bucket",
            task="TwoFoods",
            task_kwargs={"condition": condition["id"]},
            factor="food_pattern",
            seeds=[0, 1, 2, 3, 4],
            instruction=condition["instruction"],
            counterfactual_group="DP-SE-01",
            reference_plan=[PlanStep(subtask="place_and_lift", predicate="native_success")],
            notes="Solver results: reports/check_task_final.json.",
        )
        for condition in design["conditions"]
    ]
