"""Spatial: a left/right reference fixes a degree of freedom that varies in training.

Each task is one mother scene with two mutually exclusive conditions (start
from the left / from the right), scored as a counterfactual group. Success is
the mother's native success plus the start-side order check.
"""

from platforms.robodojo.tasks._spatial_order import DIRECTIONS
from platforms.robodojo.variants.instruct._acceptance import mark
from xsteer.schema.suite import SuiteEntry

SEEDS = [0, 1]
# The -a entries' evaluation seeds: pinned layouts that pass check_task
# (env/layouts/<task>.sources.json). Each skips the layout its Imitate demo used.
SEEDS_A = {
    "fill-pen-holder": [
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
    ],
    "stack-bowls": [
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
        24,
        25,
    ],
    "put-bottles-into-dustbin": [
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
    ],
    "swap-T": [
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
    ],
    "make-toast": [
        0,
        1,
        3,
        4,
        5,
        6,
        7,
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
        24,
        25,
        26,
        27,
    ],
}
NOTE = (
    "Official eval layout set 0; inspected pilot seeds, not held-out. 'Left' is the robot's "
    "left in the head camera (world -x). Solver is an explicit state fixture, not a robot "
    "policy. No annotation production required."
)


def _pair(name, mother, factor, instruction, reference_plan, seeds=SEEDS, notes=NOTE):
    task = f"{mother}_spatial"
    return [
        SuiteEntry(
            entry_id=f"robodojo-spatial-{name}-{'a' if side == 'left' else 'b'}",
            platform="robodojo",
            track="instruct",
            split="spatial",
            base_task=mother,
            task=task,
            task_kwargs={"layout_set": 0, "start_side": side},
            seeds=list(SEEDS_A.get(name, seeds) if side == "left" else seeds),
            factor=factor,
            factor_tags=["spatial_reference", "left_right", factor],
            instruction=instruction(side),
            counterfactual_group=f"robodojo-spatial-{name}",
            reference_plan=reference_plan(side),
            notes=notes,
        )
        for side in DIRECTIONS
    ]


def build_fill_pen_holder():
    from platforms.robodojo.tasks._spatial_instructions import fill_pen_holder as text

    return _pair(
        "fill-pen-holder",
        "fill_pen_holder",
        "start_side_order",
        text,
        lambda side: [
            *[
                {
                    "subtask": f"Insert pen {k} counting from the {side}",
                    "target_ids": ["target0", "target1", "target2", "target3"],
                    "predicate": f"spatial_first_{k}_in_order",
                }
                for k in range(1, 5)
            ],
            {
                "subtask": "Put the holder down upright and return both arms",
                "target_ids": ["pen_holder"],
                "predicate": "spatial_complete",
            },
        ],
    )


def build_stack_bowls():
    from platforms.robodojo.tasks._spatial_instructions import stack_bowls as text

    return _pair(
        "stack-bowls",
        "stack_bowls",
        "start_side_base",
        text,
        lambda side: [
            {
                "subtask": f"Nest the middle bowl into the {side}most bowl",
                "target_ids": ["bowl0", "bowl1", "bowl2"],
                "predicate": "spatial_first_2_in_order",
            },
            {
                "subtask": "Nest the remaining bowl on top and return both arms",
                "target_ids": ["bowl0", "bowl1", "bowl2"],
                "predicate": "spatial_complete",
            },
        ],
    )


def build_put_bottles_into_dustbin():
    from platforms.robodojo.tasks._spatial_instructions import put_bottles_into_dustbin as text

    bottles = ["bottle0", "bottle1", "bottle2", "bottle3"]
    return _pair(
        "put-bottles-into-dustbin",
        "put_bottles_into_dustbin",
        "start_side_order",
        text,
        lambda side: [
            *[
                {
                    "subtask": f"Throw bottle {k} counting from the {side} into the dustbin",
                    "target_ids": bottles,
                    "predicate": f"spatial_first_{k}_in_order",
                }
                for k in range(1, 5)
            ],
            {"subtask": "Return both arms", "target_ids": [], "predicate": "spatial_complete"},
        ],
    )


def build_swap_T():
    from platforms.robodojo.tasks._spatial_instructions import swap_T as text

    return _pair(
        "swap-T",
        "swap_T",
        "start_side_first_object",
        text,
        lambda side: [
            {
                "subtask": f"Move the {side} T-shaped block first",
                "target_ids": ["t0", "t1"],
                "predicate": "spatial_first_1_in_order",
            },
            {
                "subtask": "Swap the two blocks into each other's poses and return both arms",
                "target_ids": ["t0", "t1"],
                "predicate": "spatial_complete",
            },
        ],
    )


def build_make_toast():
    from platforms.robodojo.tasks._spatial_instructions import make_toast as text

    return _pair(
        "make-toast",
        "make_toast",
        "side_selection",
        text,
        lambda side: [
            {
                "subtask": f"Put the two slices at the {side} end of the shelf into the toaster",
                "target_ids": ["bread_0", "bread_1", "bread_2", "bread_3", "toaster"],
                "predicate": "spatial_first_1_in_order",
            },
            {
                "subtask": "Press the lever down and return both arms",
                "target_ids": ["toaster"],
                "predicate": "spatial_complete",
            },
        ],
    )


TASK_BUILDERS = {
    "fill_pen_holder_spatial": build_fill_pen_holder,
    "stack_bowls_spatial": build_stack_bowls,
    "put_bottles_into_dustbin_spatial": build_put_bottles_into_dustbin,
    "swap_T_spatial": build_swap_T,
    "make_toast_spatial": build_make_toast,
}


def build():
    return mark([entry for builder in TASK_BUILDERS.values() for entry in builder()])
