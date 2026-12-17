"""Pilot semantic tasks; not a frozen held-out evaluation suite."""

from platforms.robodojo.tasks._coin_selection import instruction as coin_instruction
from platforms.robodojo.tasks._mug_order import REFERENCES as MUG_REFS
from platforms.robodojo.tasks._mug_order import ROLES
from platforms.robodojo.tasks._mug_order import instruction as mug_instruction
from platforms.robodojo.tasks._pen_insertion_order import instruction as pen_instruction
from platforms.robodojo.tasks._sorting_order import instruction
from platforms.robodojo.tasks._table_order import ITEMS, REFERENCES, SUPPORTS
from platforms.robodojo.tasks._table_order import instruction as table_instruction
from platforms.robodojo.variants.instruct._acceptance import mark
from xsteer.schema.suite import SuiteEntry

# A entries: 25 check_task-validated seeds (pinned layout file names); B keeps pilot seeds 0 and 1.
A_SEEDS = {
    "classify_objects": (
        0,
        1,
        20,
        34,
        42,
        44,
        200,
        201,
        202,
        203,
        204,
        206,
        208,
        209,
        210,
        211,
        213,
        214,
        216,
        217,
        218,
        220,
        221,
        222,
        224,
    ),
    "fill_pen_holder": (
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
    "hang_mugs": (
        0,
        1,
        7,
        16,
        200,
        201,
        202,
        203,
        204,
        205,
        206,
        207,
        208,
        209,
        210,
        211,
        212,
        213,
        214,
        215,
        216,
        217,
        218,
        219,
        220,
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
    "deposit_coin": (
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


def build_classify_objects():
    entries = []
    # These IDs are verified in both pinned pilot layouts. The task itself
    # resolves categories from asset records rather than assuming cat numbers.
    targets = {
        "pen": ["cat1_0", "cat1_1"],
        "action_camera": ["cat2_0", "cat2_1", "cat2_2"],
        "toy_car": ["cat0_0", "cat0_1", "cat0_2"],
    }
    for suffix, order in (
        ("a", ["pen", "action_camera", "toy_car"]),
        ("b", ["toy_car", "action_camera", "pen"]),
    ):
        entries.append(
            SuiteEntry(
                entry_id=f"robodojo-semantic-classify-objects-{suffix}",
                platform="robodojo",
                track="instruct",
                split="semantic",
                base_task="classify_objects",
                task="classify_objects_semantic",
                task_kwargs={"layout_set": 0, "category_order": order},
                seeds=list(A_SEEDS["classify_objects"]) if suffix == "a" else [0, 1],
                factor="semantic_category_order",
                factor_tags=["functional_reference", "category_order"],
                instruction=instruction(order),
                counterfactual_group="robodojo-classify-objects-semantic-order",
                reference_plan=[
                    {
                        "subtask": f"Sort {c}",
                        "target_ids": targets[c],
                        "predicate": f"classify_objects_semantic_{c}",
                    }
                    for c in order
                ],
                notes=(
                    "Development/pilot layouts only: upstream layout set 0 files 3 and 4. "
                    "Seeds have been inspected for task design and must not be reused as "
                    "held-out evaluation seeds. Solver uses explicit state-setting fixtures, "
                    "not robot grasping. No annotation production required."
                ),
            )
        )
    return entries


def build_fill_pen_holder():
    entries = []
    targets = {"pen": ["target0", "target1"], "oil_pen": ["target2", "target3"]}
    for suffix, order in (("a", ["pen", "oil_pen"]), ("b", ["oil_pen", "pen"])):
        entries.append(
            SuiteEntry(
                entry_id=f"robodojo-semantic-fill-pen-holder-{suffix}",
                platform="robodojo",
                track="instruct",
                split="semantic",
                base_task="fill_pen_holder",
                task="fill_pen_holder_semantic",
                task_kwargs={"layout_set": 0, "category_order": order},
                seeds=list(A_SEEDS["fill_pen_holder"]) if suffix == "a" else [0, 1],
                factor="semantic_pen_type_order",
                factor_tags=["functional_reference", "category_order"],
                instruction=pen_instruction(order),
                counterfactual_group="robodojo-fill-pen-holder-semantic-order",
                reference_plan=[
                    {
                        "subtask": "Pick up and hold the upright pen holder",
                        "target_ids": ["pen_holder"],
                        "predicate": "fill_pen_holder_semantic_holder_picked_up",
                    },
                    *[
                        {
                            "subtask": f"Insert {category}",
                            "target_ids": targets[category],
                            "predicate": f"fill_pen_holder_semantic_{category}",
                        }
                        for category in order
                    ],
                    {
                        "subtask": "Return the filled holder to the table and return both arms",
                        "target_ids": ["pen_holder"],
                        "predicate": "fill_pen_holder_semantic_complete",
                    },
                ],
                notes=(
                    "Unmodified upstream layout set 0 files 0 and 1; inspected pilot seeds, "
                    "not held-out evaluation. One hand holds the holder during insertion. "
                    "Solver uses explicit state fixtures, not an autonomous robot policy. "
                    "No annotation production required."
                ),
            )
        )
    return entries


def build_hang_mugs():
    return [
        SuiteEntry(
            entry_id=f"robodojo-semantic-hang-mugs-{suffix}",
            platform="robodojo",
            track="instruct",
            split="semantic",
            base_task="hang_mugs",
            task="hang_mugs_semantic",
            task_kwargs={"layout_set": 0, "mug_order": list(order)},
            seeds=list(A_SEEDS["hang_mugs"]) if suffix == "a" else [0, 1],
            factor="semantic_mug_order",
            factor_tags=["object_identity", "attribute_reference", "object_order"],
            instruction=mug_instruction(order),
            counterfactual_group="robodojo-hang-mugs-semantic-order",
            reference_plan=[
                *[
                    {
                        "subtask": f"Hang and release {MUG_REFS[role]}",
                        "predicate": f"hang_mugs_semantic_{role}",
                    }
                    for role in order
                ],
                {
                    "subtask": "Leave all three mugs hanging and return both arms",
                    "target_ids": ["mug0", "mug1", "mug2", "cup_holder"],
                    "predicate": "hang_mugs_semantic_complete",
                },
            ],
            notes=(
                "Upstream pilot layouts 0 and 1 with only mug0 replaced by pumpkin mug 14 "
                "and its published mass/friction. All initial poses and other objects unchanged. "
                "A/B share both layouts and differ only in order. Solver is a physical "
                "state fixture, not a robot policy."
            ),
        )
        for suffix, order in (("a", ROLES), ("b", ROLES[::-1]))
    ]


def build_organize_table():
    return [
        SuiteEntry(
            entry_id=f"robodojo-semantic-organize-table-{suffix}",
            platform="robodojo",
            track="instruct",
            split="semantic",
            base_task="organize_table",
            task="organize_table_semantic",
            task_kwargs={"layout_set": 0, "item_order": list(order)},
            seeds=list(A_SEEDS["organize_table"]) if suffix == "a" else [0, 1],
            factor="semantic_organization_order",
            factor_tags=["functional_reference", "object_order"],
            instruction=table_instruction(order),
            counterfactual_group="robodojo-organize-table-semantic-order",
            reference_plan=[
                *[
                    {
                        "subtask": f"Place and release {REFERENCES[item]}",
                        "target_ids": [item, SUPPORTS.get(item, "frame")],
                        "predicate": f"organize_table_semantic_{item}",
                    }
                    for item in order
                ],
                {
                    "subtask": "Leave all items in place, open grippers and return both arms",
                    "target_ids": list(ITEMS),
                    "predicate": "organize_table_semantic_complete",
                },
            ],
            notes=(
                "Upstream pilot layouts 0 and 1, not held-out; seed 1 alarm shifted "
                "left 0.12 m to clear keyboard-first placement. "
                "A/B share scenes and differ in requested placement order. "
                "Solver uses physical state fixtures, not a robot policy. "
                "No annotation production required."
            ),
        )
        for suffix, order in (("a", ITEMS), ("b", ITEMS[::-1]))
    ]


def build_deposit_coin():
    return [
        SuiteEntry(
            entry_id=f"robodojo-semantic-deposit-coin-{suffix}",
            platform="robodojo",
            track="instruct",
            split="semantic",
            base_task="deposit_coin",
            task="deposit_coin_semantic",
            task_kwargs={"layout_set": 0, "target_color": color},
            seeds=list(A_SEEDS["deposit_coin"]) if suffix == "a" else [0, 1],
            factor="semantic_coin_color",
            factor_tags=["color_reference", "object_selection"],
            instruction=coin_instruction(color),
            counterfactual_group="robodojo-deposit-coin-semantic-color",
            reference_plan=[
                {
                    "subtask": f"Deposit only the {color}-colored coin and return both arms",
                    "target_ids": ["coin0", "coin1", "piggy_bank"],
                    "predicate": "deposit_coin_semantic_complete",
                }
            ],
            notes=(
                "Original coin geometry/physics duplicated with its holder; "
                "silver material override. "
                "Color roles swap across pilot seeds. State fixture, not a robot policy."
            ),
        )
        for suffix, color in (("a", "gold"), ("b", "silver"))
    ]


def build():
    return mark(
        build_classify_objects()
        + build_fill_pen_holder()
        + build_hang_mugs()
        + build_organize_table()
        + build_deposit_coin()
    )
