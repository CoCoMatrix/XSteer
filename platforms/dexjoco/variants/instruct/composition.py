"""Registered composition variants; execution acceptance is tracked separately."""

import json
from pathlib import Path

from xsteer.schema.suite import PlanStep, SuiteEntry


def build():
    catalog = json.loads((Path(__file__).parents[2] / "design_catalog.json").read_text())
    design = next(row for row in catalog if row["id"] == "DP-CO-01")
    entries = [
        SuiteEntry(
            entry_id=f"{design['id']}-{condition['id']}",
            platform="dexjoco",
            track="instruct",
            split="composition",
            base_task=design["base_task"],
            task="OrderedIpad",
            task_kwargs={"condition": condition["id"]},
            factor="button_order",
            seeds=[0, 1, 2, 3, 4],
            instruction=condition["instruction"],
            counterfactual_group=design["id"],
            reference_plan=[PlanStep(subtask="grasp_and_unlock", predicate="native_success")],
            notes="Solver results: reports/check_task_final.json.",
        )
        for condition in design["conditions"]
    ]

    design = next(row for row in catalog if row["id"] == "DP-CO-02")
    entries.extend(
        SuiteEntry(
            entry_id=f"{design['id']}-{condition['id']}",
            platform="dexjoco",
            track="instruct",
            split="composition",
            base_task=design["base_task"],
            task="OrderedGlasses",
            task_kwargs={"condition": condition["id"]},
            factor="temple_order",
            seeds=[0, 1, 2, 3, 4],
            instruction=condition["instruction"],
            counterfactual_group=design["id"],
            reference_plan=[PlanStep(subtask="fold_and_place", predicate="native_success")],
            notes="Solver results: reports/check_task_final.json.",
        )
        for condition in design["conditions"]
    )
    return entries
