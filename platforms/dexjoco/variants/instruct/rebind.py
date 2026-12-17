"""Rebind the folded glasses to one of two existing receiving containers."""

import json
from pathlib import Path

from xsteer.schema.suite import PlanStep, SuiteEntry


def build():
    catalog = json.loads((Path(__file__).parents[2] / "design_catalog.json").read_text())
    design = next(item for item in catalog if item["id"] == "DP-RE-01")
    return [
        SuiteEntry(
            entry_id=f"DP-RE-01-{condition['id']}",
            platform="dexjoco",
            track="instruct",
            split="rebind",
            base_task="fold_glasses",
            task="GlassesContainers",
            task_kwargs={"condition": condition["id"]},
            factor="receiving_container",
            seeds=[0, 1, 2, 3, 4],
            instruction=condition["instruction"],
            counterfactual_group="DP-RE-01",
            reference_plan=[PlanStep(subtask="fold_and_place", predicate="native_success")],
            notes="A passes 4/5; B fails at 3/5. See reports/check_task_final.json.",
        )
        for condition in design["conditions"]
    ]
