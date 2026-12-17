"""Composition: a new chain of subtasks taken from different mother tasks.

Every chain starts with pour_liquid_into_cup and continues with one step of
another mother (put_bottles_into_dustbin, organize_table, fasten_screws) in one
scene built from their official layouts. The instruction lists the steps in
order; success is both mothers' end-state checks plus the step order.
"""

from platforms.robodojo.tasks._composition_instructions import DRAWER, DUSTBIN, SCREW
from platforms.robodojo.variants.instruct._acceptance import mark
from xsteer.schema.suite import SuiteEntry

NOTE = (
    "Pinned pilot layouts: official pour_liquid_into_cup eval set 0 files 0 and 1 plus the "
    "second mother's objects at their official poses; not held-out. Solver is a state "
    "fixture (wine particles placed in the cup, then the second object placed), not a robot "
    "policy."
)
# 25 check_task-validated seeds per chain (pinned layout file names).
SEEDS = {
    "pour_liquid_then_dustbin_composition": (
        0,
        1,
        3,
        4,
        5,
        6,
        7,
        8,
        9,
        10,
        11,
        12,
        13,
        14,
        15,
        16,
        17,
        18,
        19,
        20,
        21,
        22,
        23,
        24,
        25,
    ),
    "pour_liquid_then_drawer_composition": (
        0,
        1,
        3,
        4,
        5,
        6,
        7,
        8,
        9,
        10,
        11,
        12,
        13,
        14,
        15,
        16,
        17,
        18,
        19,
        20,
        21,
        22,
        23,
        24,
        25,
    ),
    "pour_liquid_then_fasten_screw_composition": (
        0,
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
        9,
        10,
        11,
        12,
        13,
        14,
        15,
        16,
        17,
        18,
        19,
        20,
        21,
        22,
        23,
        24,
    ),
}
POUR = {
    "subtask": "Pour the liquid into the cup and stand the bottle upright",
    "target_ids": ["bottle", "cup"],
    "predicate": "composition_poured",
}


def _entry(task, second_mother, instruction, step, step_text, targets):
    name = task.removesuffix("_composition").replace("_", "-")
    return SuiteEntry(
        entry_id=f"robodojo-composition-{name}",
        platform="robodojo",
        track="instruct",
        split="composition",
        base_task="pour_liquid_into_cup",
        task=task,
        task_kwargs={"layout_set": 0},
        seeds=list(SEEDS[task]),
        factor="cross_task_chain",
        factor_tags=["chain_length_2", "pour_liquid_into_cup", second_mother],
        instruction=instruction,
        reference_plan=[
            POUR,
            {"subtask": step_text, "target_ids": targets, "predicate": f"composition_{step}"},
            {
                "subtask": "Return both arms",
                "target_ids": targets,
                "predicate": "composition_complete",
            },
        ],
        notes=NOTE,
    )


def build():
    return mark(
        [
            _entry(
                "pour_liquid_then_dustbin_composition",
                "put_bottles_into_dustbin",
                DUSTBIN,
                "binned",
                "Throw the bottle into the dustbin",
                ["bottle", "dustbin"],
            ),
            _entry(
                "pour_liquid_then_drawer_composition",
                "organize_table",
                DRAWER,
                "on_drawer",
                "Stand the bottle on top of the drawer",
                ["bottle", "drawer"],
            ),
            _entry(
                "pour_liquid_then_fasten_screw_composition",
                "fasten_screws",
                SCREW,
                "fastened",
                "Screw the nut onto the bolt of the same color",
                ["nut", "bolt"],
            ),
        ]
    )
