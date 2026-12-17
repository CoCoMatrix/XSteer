"""Eight cross-binding tasks: six destination rebindings plus two order rebindings."""

from platforms.robotwin.tasks.catalog import FINISH_OPEN, HELDOUT_TASKS, UPSTREAM_COMMIT
from platforms.robotwin.tasks.pair_catalog import ORDER_REBIND, REBIND
from xsteer.schema.suite import PlanStep, SuiteEntry

# Preserve the larger native action budget for both bindings in each group.
STEP_BUDGETS = {"RB-P1": 800, "RB-P2": 400, "RB-P3": 1700}

# Accepted by main on 2026-11-22: check_task green on both registered seeds and the
# review image read against the instruction. The two order families were reclassified
# from Spatial the same day and re-reviewed in place.
ACCEPTED = {f"RT-REB-{i:03}" for i in range(1, 9)} | {"RT-REB-007-S", "RT-REB-008-S"}

COMPANION_GOALS = {
    ("RB-P1", "A"): "End with the fries on the tray.",
    ("RB-P1", "C"): "End with the other can in the blue plasticbox.",
    ("RB-P3", "C"): "End with the other two bottles in the black dustbin.",
}


def entries(include_controls=False):
    result = []
    for i, (pair, mothers, a, b, c, d) in enumerate(REBIND):
        names = dict(A=a, B=b, C=c, D=d)
        for condition in ("AD", "CB", "AB", "CD") if include_controls else ("AD", "CB"):
            control = condition in ("AB", "CD")
            task_id = (
                f"{pair}-{condition}" if control else f"RT-REB-{2 * i + 1 + (condition == 'CB'):03}"
            )
            prep = "in" if condition[1] == "D" and i in (0, 2) else "on"
            if pair == "RB-P2":
                prep = "in the center of"  # pad 3 cm, scale 3.5 cm tolerance
            mother = mothers[condition[0] == "C"]
            companion = COMPANION_GOALS.get((pair, condition[0]))
            origin = " from the table" if companion and condition[0] == "C" else ""
            instruction = (
                f"Place the {names[condition[0]]}{origin} {prep} the {names[condition[1]]}."
            )
            if companion:
                instruction += " " + companion
            instruction += FINISH_OPEN
            result.append(
                SuiteEntry(
                    entry_id=task_id,
                    platform="robotwin",
                    track="instruct",
                    split="rebind",
                    base_task=mother,
                    task="Rebind_" + pair,
                    task_kwargs={"condition": condition, "step_budget": STEP_BUDGETS[pair]},
                    counterfactual_group=None if control else f"robotwin-{pair}",
                    factor="object_target_binding",
                    factor_tags=[pair, "control" if control else "cross"],
                    seeds=[100000, 100001],
                    instruction=instruction,
                    reference_plan=[
                        PlanStep(
                            subtask="place the selected object at its instructed destination",
                            target_ids=list(condition),
                            predicate="paired_success",
                        )
                    ],
                    heldout_tasks=list(HELDOUT_TASKS),
                    acceptance="accepted" if task_id in ACCEPTED else "candidate",
                    notes=f"upstream={UPSTREAM_COMMIT}; matched evaluation fixture; "
                    "controls and oracles excluded from D0; actual training binding audit pending",
                )
            )
    return result


def order_entries():
    """The two ranking families, whose binding is an order rather than a destination.

    Their mother accepts exactly one order, so the reversed order is the cross
    condition and the official order is the seen control. Both stay in the suite so
    the pair remains mutually exclusive under one seed; only the cross condition
    counts as a new task.
    """
    result = []
    for i, (mother, category, seen, cross) in enumerate(ORDER_REBIND, 7):
        task_id = f"RT-REB-{i:03}"
        for condition, instruction, role in (("B", cross, "cross"), ("A", seen, "control")):
            entry_id = task_id if role == "cross" else f"{task_id}-S"
            result.append(
                SuiteEntry(
                    entry_id=entry_id,
                    platform="robotwin",
                    track="instruct",
                    split="rebind",
                    base_task=mother,
                    task="Rebind_" + category,
                    task_kwargs={"condition": condition, "step_budget": 1200},
                    counterfactual_group=f"robotwin-{category}",
                    factor="order_binding",
                    factor_tags=[category, role],
                    seeds=[100000, 100001],
                    instruction=instruction,
                    reference_plan=[
                        PlanStep(
                            subtask="arrange the blocks in the instructed order",
                            predicate="paired_success",
                        )
                    ],
                    heldout_tasks=list(HELDOUT_TASKS),
                    acceptance="accepted" if entry_id in ACCEPTED else "candidate",
                    notes=f"upstream={UPSTREAM_COMMIT}; the mother's native predicate accepts only "
                    "the official order, so the reversed order is the cross binding and the "
                    "official order is the seen control; controls are not counted as new tasks",
                )
            )
    return result


def build():
    return entries() + order_entries()
