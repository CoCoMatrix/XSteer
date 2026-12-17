"""Rebind pilot entries: seen objects, targets and actions; the binding is contrary to habit.

Each task has two cross conditions (A/B) in one counterfactual group; both differ from
the trained binding, and the trained execution fails both. Seeds are inspected pilot
seeds, not held-out evaluation seeds. Solvers are explicit state fixtures, not robot
policies; no annotation production is required.
"""

from platforms.robodojo.tasks._rebind_catalog import (
    COVER_ORDERS,
    SCREW_PAIRINGS,
    STORE_INSTRUCTIONS,
    STORE_ORDERS,
    TABLE_ORDERS,
    TOAST_INSTRUCTIONS,
    TOAST_ORDERS,
    XYLO_INSTRUCTIONS,
    XYLO_ORDERS,
    cover_instruction,
    screw_instruction,
    table_instruction,
)
from platforms.robodojo.variants.instruct._acceptance import mark
from xsteer.schema.suite import SuiteEntry

FIXTURE = "Solver uses explicit state fixtures followed by physics, not a robot policy."
# A entries: 25 check_task-validated seeds (pinned layout file names); B entries keep the
# pilot seeds 0 and 1.
A_SEEDS = {
    "cover_blocks": (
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
    "play_Xylophone": (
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
    "make_toast": (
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
    "store_laptop_and_headphones": (
        0,
        1,
        2,
        3,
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
    "organize_table": (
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
    "fasten_screws": (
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


def _plan(task, milestones, subtasks):
    return [
        {"subtask": s, "predicate": f"{task}_{m.replace(':', '_').replace('>=', '_ge_')}"}
        for m, s in zip(milestones, subtasks, strict=True)
    ] + [{"subtask": "Finish with the instructed final state", "predicate": f"{task}_complete"}]


def _entry(task, mother, suffix, kwargs, instruction, factor, tags, plan, notes, seeds=(0, 1)):
    if suffix == "a" and mother in A_SEEDS:
        seeds = A_SEEDS[mother]
    return SuiteEntry(
        entry_id=f"robodojo-rebind-{mother.replace('_', '-').lower()}-{suffix}",
        platform="robodojo",
        track="instruct",
        split="rebind",
        base_task=mother,
        task=task,
        task_kwargs={"layout_set": 0, **kwargs},
        seeds=list(seeds),
        factor=factor,
        factor_tags=["cross", *tags],
        instruction=instruction,
        counterfactual_group=f"robodojo-{mother.replace('_', '-').lower()}-rebind",
        reference_plan=plan,
        notes=f"{notes} {FIXTURE}",
    )


def build_cover_blocks():
    task = "cover_blocks_rebind"
    return [
        _entry(
            task,
            "cover_blocks",
            s,
            {"uncover_order": list(o)},
            cover_instruction(o),
            "uncover_order_binding",
            ["order"],
            _plan(task, [f"uncovered:{c}" for c in o], [f"Uncover the {c} block" for c in o]),
            "Trained uncover order red, green, blue (native reward, single template); "
            "both A/B orders differ from it at every position. Native layouts.",
        )
        for s, o in COVER_ORDERS.items()
    ]


def build_play_xylophone():
    task = "play_Xylophone_rebind"
    return [
        _entry(
            task,
            "play_Xylophone",
            s,
            {"key_order": name},
            XYLO_INSTRUCTIONS[name],
            "strike_order_binding",
            ["order"],
            _plan(
                task,
                [f"hit:{k}" for k in XYLO_ORDERS[name]],
                [f"Strike key {k + 1} from the left" for k in XYLO_ORDERS[name]],
            ),
            "Trained order: all eight keys left to right (native staged reward). Native layouts.",
        )
        for s, name in (("a", "right_to_left"), ("b", "middle_left_then_right"))
    ]


def build_make_toast():
    task = "make_toast_rebind"
    steps = {
        "lever_down": "Press the toaster lever down",
        "bread>=1": "Place one slice into a slot",
        "bread>=2": "Place the second slice into the other slot",
    }
    return [
        _entry(
            task,
            "make_toast",
            s,
            {"press_order": name},
            TOAST_INSTRUCTIONS[name],
            "action_order_binding",
            ["order", "articulation"],
            _plan(task, TOAST_ORDERS[name], [steps[m] for m in TOAST_ORDERS[name]]),
            "Trained: both slices, then one lever press (13/14 annotated demos). Native layouts.",
        )
        for s, name in (("a", "press_first"), ("b", "press_between"))
    ]


def build_store_laptop():
    task = "store_laptop_and_headphones_rebind"
    steps = {
        "laptop_closed": "Close the laptop",
        "laptop_stored": "Place the laptop into the vertical stand",
        "headset_hung": "Hang the headphones",
    }
    return [
        _entry(
            task,
            "store_laptop_and_headphones",
            s,
            {"step_order": name},
            STORE_INSTRUCTIONS[name],
            "action_order_binding",
            ["order", "articulation"],
            _plan(task, STORE_ORDERS[name], [steps[m] for m in STORE_ORDERS[name]]),
            "Trained: headphones, close, store (22/22 annotated demos). Native layouts.",
        )
        for s, name in (("a", "laptop_first"), ("b", "headphones_between"))
    ]


def build_organize_table():
    task = "organize_table_rebind"
    return [
        _entry(
            task,
            "organize_table",
            s,
            {"item_order": list(o)},
            table_instruction(o),
            "placement_order_binding",
            ["order"],
            [
                *(
                    {
                        "subtask": f"Place and release the {i}",
                        "predicate": f"organize_table_semantic_{i}",
                    }
                    for i in o
                ),
                {
                    "subtask": "Leave all items in place and return both arms",
                    "predicate": "organize_table_semantic_complete",
                },
            ],
            "Trained wording lists alarm, figurine, mouse, keyboard; audited demos (20/20) place "
            "alarm/figurine first and mouse then keyboard last. A/B derange every position "
            "and every trained adjacent pair. Reuses organize_table_semantic's pinned "
            "layouts and ordered-release rule.",
        )
        for s, o in TABLE_ORDERS.items()
    ]


def build_fasten_screws():
    task = "fasten_screws_rebind"
    return [
        _entry(
            task,
            "fasten_screws",
            s,
            {"pairing": s},
            screw_instruction(p),
            "object_target_binding",
            ["pairing"],
            [
                *(
                    {
                        "subtask": f"Fasten the {a} piece onto the {b} piece",
                        "predicate": f"{task}_{a}_{b}",
                    }
                    for a, b in p
                ),
                {
                    "subtask": "Open both grippers and return both arms",
                    "predicate": f"{task}_complete",
                },
            ],
            "Trained: same-color pairing (native reward). A/B swap two colors and keep one matched "
            "pair (involutions: role-agnostic). Pinned blue/white/red layouts.",
        )
        for s, p in SCREW_PAIRINGS.items()
    ]


def build():
    return mark(
        [
            *build_cover_blocks(),
            *build_play_xylophone(),
            *build_make_toast(),
            *build_store_laptop(),
            *build_organize_table(),
            *build_fasten_screws(),
        ]
    )
