"""Task-scoped Motion builders; layout-0 pilots, not a held-out benchmark.

Each builder selects only its own task, as in semantic.py. The split-level
build() preserves all nine validated entries and their original order.
"""

from platforms.robodojo.tasks.deposit_coin_motion import MOTION_PROMPT, ObstacleSpec
from platforms.robodojo.variants.instruct._acceptance import mark
from xsteer.schema.suite import PlanStep, SuiteEntry

# Evaluation seeds: pinned layouts that pass check_task (env/layouts/<task>.sources.json).
# Seed 0 is each entry's original scene; none is the layout its Imitate demo used.
SEEDS = {
    "robodojo-motion-deposit-coin-obstacle-l02_w06_h30": [
        0,
        7,
        9,
        11,
        12,
        19,
        24,
        25,
        27,
        30,
        32,
        35,
        40,
        42,
        44,
        45,
        55,
        58,
        3,
        4,
        6,
        10,
        13,
        14,
        15,
    ],
    "robodojo-motion-insert-key": [
        0,
        2,
        3,
        5,
        6,
        8,
        9,
        11,
        15,
        16,
        19,
        20,
        21,
        22,
        25,
        26,
        27,
        29,
        33,
        34,
        38,
        40,
        41,
        42,
        43,
    ],
    "robodojo-motion-plug-in-charger": [
        0,
        6,
        12,
        14,
        16,
        18,
        20,
        23,
        25,
        28,
        30,
        31,
        32,
        34,
        35,
        37,
        46,
        52,
        2,
        4,
        8,
        10,
        13,
        17,
        21,
    ],
    "robodojo-motion-hang-mugs": [
        0,
        1,
        2,
        3,
        4,
        5,
        6,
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
    "robodojo-motion-sort-nesting-dolls-by-size": [
        0,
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
        18,
        19,
        20,
        21,
        22,
        23,
        25,
        26,
        27,
    ],
    "robodojo-motion-push-T": [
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
    "robodojo-motion-stack-bowls": [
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
    "robodojo-motion-bottle-grasp-upper": [
        0,
        8,
        42,
        2001,
        2003,
        2005,
        2006,
        2007,
        2009,
        2010,
        2011,
        2012,
        2013,
        2014,
        2015,
        2016,
        2017,
        2018,
        2019,
        2020,
        2021,
        2023,
        2024,
        2025,
        2028,
    ],
    "robodojo-motion-bottle-grasp-lower": [
        0,
        8,
        42,
        2001,
        2003,
        2005,
        2006,
        2007,
        2009,
        2010,
        2011,
        2012,
        2013,
        2014,
        2015,
        2016,
        2017,
        2018,
        2019,
        2020,
        2021,
        2023,
        2024,
        2025,
        2028,
    ],
}


def make_entry(
    *,
    length=ObstacleSpec.length,
    width=ObstacleSpec.width,
    height=ObstacleSpec.height,
    seeds=(0,),
    layout_set=0,
):
    spec = ObstacleSpec(length, width, height)
    return SuiteEntry(
        entry_id="robodojo-motion-deposit-coin-obstacle",
        platform="robodojo",
        track="instruct",
        split="motion",
        base_task="deposit_coin",
        task="deposit_coin_motion",
        task_kwargs={
            "layout_set": layout_set,
            "official_layout_index": 2,
            "obstacle_length": spec.length,
            "obstacle_width": spec.width,
            "obstacle_height": spec.height,
        },
        factor="fixed_obstacle_dimensions",
        factor_tags=["trajectory", "obstacle_avoidance"],
        seeds=list(seeds),
        instruction=MOTION_PROMPT,
        reference_plan=[
            PlanStep(
                subtask="deposit the coin while avoiding the obstacle and return both arms",
                target_ids=["coin0", "piggy_bank"],
                predicate="native_deposit_coin",
            )
        ],
        notes=(
            "Development candidate; native reward including robot return. "
            "No route-side or collision-free predicate. No physical solvability claim. "
            "Seed is an official eval layout index, not a training episode."
        ),
    )


def build_deposit_coin():
    return [
        make_entry().model_copy(
            update={
                "entry_id": "robodojo-motion-deposit-coin-obstacle-l02_w06_h30",
                "seeds": SEEDS["robodojo-motion-deposit-coin-obstacle-l02_w06_h30"],
                "notes": (
                    "Revision candidate, official layout set 0 / file deposit_coin_2.json; "
                    "pilot seed 0 explicitly maps to that pinned official file. "
                    "Right-hand pickup, physical handover, left-hand insertion requested. "
                    "New layout requires fresh physical and frozen-action validation. "
                    "Native reward unchanged."
                ),
            }
        )
    ]


MOTION_CANDIDATES = {
    "hang_mugs": {
        "prompt": (
            "Adjust your grasping height to pick up each mug from its raised pedestal, "
            "then hang all the mugs on the mug rack."
        ),
        "kwargs": {"pedestal_height": 0.035},
        "targets": ["mug0", "mug1", "mug2"],
        "factor": "initial_object_height",
    },
    "sort_nesting_dolls_by_size": {
        "prompt": (
            "Adjust your grasping height to pick up the five nesting dolls from their raised "
            "pedestals, then arrange them in a row from left to right, from smallest to largest."
        ),
        "kwargs": {"pedestal_height": 0.015},
        "targets": ["doll0", "doll1", "doll2", "doll3", "doll4"],
        "factor": "initial_object_height",
    },
    "insert_key": {
        "prompt": (
            "Pick up the key, hand it over to the other hand, insert it into the "
            "keyhole, then turn it, while avoiding the obstacle."
        ),
        "kwargs": {
            "official_layout_index": 1,
            "obstacle_length": 0.015,
            "obstacle_width": 0.06,
            "obstacle_height": 0.18,
        },
        "targets": ["key", "slot"],
        "factor": "fixed_obstacle_dimensions",
    },
    "plug_in_charger": {
        "prompt": "Plug the charger into the power strip, while avoiding the obstacle.",
        "kwargs": {
            "official_layout_index": 1,
            "obstacle_length": 0.015,
            "obstacle_width": 0.08,
            "obstacle_height": 0.24,
        },
        "targets": ["charger", "socket"],
        "factor": "fixed_obstacle_dimensions",
    },
    "stack_bowls": {
        "prompt": "Stack the three bowls together, while avoiding the obstacle.",
        "kwargs": {"obstacle_length": 0.016, "obstacle_width": 0.15, "obstacle_height": 0.13},
        "targets": ["bowl0", "bowl1", "bowl2"],
        "factor": "fixed_obstacle_dimensions",
    },
    "push_T": {
        "prompt": (
            "Push the T-shaped block to align it precisely with the gray T-shaped "
            "pad, while avoiding the obstacle."
        ),
        "kwargs": {"obstacle_length": 0.04, "obstacle_width": 0.07, "obstacle_height": 0.06},
        "targets": ["t", "target_t"],
        "factor": "fixed_obstacle_dimensions",
    },
}


def _build_candidate(base):
    """Build one task without importing its simulator implementation."""
    spec = MOTION_CANDIDATES[base]
    return [
        SuiteEntry(
            entry_id="robodojo-motion-" + base.replace("_", "-"),
            platform="robodojo",
            track="instruct",
            split="motion",
            base_task=base,
            task=base + "_motion",
            task_kwargs={"layout_set": 0, **spec["kwargs"]},
            factor=spec["factor"],
            factor_tags=["motion"],
            seeds=SEEDS["robodojo-motion-" + base.replace("_", "-")],
            instruction=spec["prompt"],
            reference_plan=[
                PlanStep(
                    subtask="complete the native task under the declared scene change",
                    target_ids=spec["targets"],
                    predicate="motion_task_complete",
                )
            ],
            notes=(
                "Development candidate, official eval layout "
                + str(spec["kwargs"].get("official_layout_index", 0))
                + " only. Physical "
                "validation is recorded in tasks/docs/"
                + base
                + "_motion/VALIDATION.md; not a policy score."
            ),
        )
    ]


def build_hang_mugs():
    return _build_candidate("hang_mugs")


def build_sort_nesting_dolls_by_size():
    return _build_candidate("sort_nesting_dolls_by_size")


def build_insert_key():
    return _build_candidate("insert_key")


def build_plug_in_charger():
    return _build_candidate("plug_in_charger")


def build_stack_bowls():
    return _build_candidate("stack_bowls")


def build_push_T():
    return _build_candidate("push_T")


def build_put_bottles_into_dustbin():
    entries = []
    for half in ("upper", "lower"):
        entries.append(
            SuiteEntry(
                entry_id="robodojo-motion-bottle-grasp-" + half,
                platform="robodojo",
                track="instruct",
                split="motion",
                base_task="put_bottles_into_dustbin",
                task="put_bottles_into_dustbin_motion",
                task_kwargs={"layout_set": 0, "pedestal_height": 0.04, "grasp_half": half},
                factor="first_pickup_height",
                factor_tags=["motion", "grasp"],
                counterfactual_group="robodojo-motion-bottle-grasp-half",
                seeds=SEEDS["robodojo-motion-bottle-grasp-" + half],
                instruction=(
                    f"Pick up the bottles by grasping the {half} half of each bottle’s "
                    "body and throw them into the dustbin, using handover when needed."
                ),
                reference_plan=[
                    PlanStep(
                        subtask="dispose of all bottles after the prescribed first grips",
                        target_ids=[f"bottle{i}" for i in range(4)],
                        predicate="motion_task_complete",
                    )
                ],
                notes=(
                    "Same scene for upper/lower. Native completion plus measured "
                    "first-pickup evidence. Geometry-based grip evidence, "
                    "not a contact-force sensor. Development candidate."
                ),
            )
        )
    return entries


TASK_BUILDERS = {
    "deposit_coin_motion": build_deposit_coin,
    "hang_mugs_motion": build_hang_mugs,
    "sort_nesting_dolls_by_size_motion": build_sort_nesting_dolls_by_size,
    "insert_key_motion": build_insert_key,
    "plug_in_charger_motion": build_plug_in_charger,
    "stack_bowls_motion": build_stack_bowls,
    "push_T_motion": build_push_T,
    "put_bottles_into_dustbin_motion": build_put_bottles_into_dustbin,
}


def make_motion_entries():
    """Compatibility entry point for the seven-task physical diagnostic runner."""
    return [
        entry
        for task, builder in TASK_BUILDERS.items()
        if task != "deposit_coin_motion"
        for entry in builder()
    ]


def build():
    return mark([entry for builder in TASK_BUILDERS.values() for entry in builder()])
