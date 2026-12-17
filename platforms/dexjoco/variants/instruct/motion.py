"""Carry folded glasses or a hammer through the selected obstacle passage."""

import json
from pathlib import Path

from xsteer.schema.suite import PlanStep, SuiteEntry


def build():
    catalog = json.loads((Path(__file__).parents[2] / "design_catalog.json").read_text())
    tasks = {
        "DP-MO-01": (
            "fold_glasses",
            "GlassesBarrier",
            "Solver results: reports/check_task_final.json.",
        ),
        "DP-MO-02": (
            "hammer_nail",
            "HammerGuard",
            "Solver results: reports/check_task_final.json.",
        ),
    }
    entries = []
    for design in catalog:
        if design["id"] not in tasks:
            continue
        base, task, notes = tasks[design["id"]]
        for condition in design["conditions"]:
            entries.append(
                SuiteEntry(
                    entry_id=f"{design['id']}-{condition['id']}",
                    platform="dexjoco",
                    track="instruct",
                    split="motion",
                    base_task=base,
                    task=task,
                    task_kwargs={"condition": condition["id"]},
                    factor="barrier_passage",
                    seeds=[0, 1, 2, 3, 4],
                    instruction=condition["instruction"],
                    counterfactual_group=design["id"],
                    reference_plan=[
                        PlanStep(subtask="carry_and_complete", predicate="native_success")
                    ],
                    notes=notes,
                )
            )
    return entries
