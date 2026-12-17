"""Opt-in, unranked review proposals; D0 audit and policy pilot pending."""

from xsteer.schema.suite import NovelAudit, PlanStep, SuiteEntry

from ...tasks.catalog import NOVEL_TASKS, PROPOSALS, event_order, specification

FACTORS = {
    "semantic": "object_category",
    "spatial": "spatial_relation",
    "rebind": "object_target_binding",
    "motion": "motion_constraint",
    "composition": "placement_order",
}

SEEDS = [100000, 100001, 100002, 100003, 100004]

# One entry means one goal, so the four shelf and basket Novel tasks pin the object
# they ask for, and the level-to-level pair also pins the target level. Their sentence
# is then the same under every seed and can live in the entry like every other split.
NOVEL_GOALS = {
    "PnPObjectsShelfToCounter": {"obj_groups": "tomato"},
    "PnPObjectsTieredBasketToCounter": {"obj_groups": "apple"},
    "PnPObjectsShelfLevelToLevel": {"obj_groups": "banana", "target_level": 1},
    "PnPObjectsTieredBasketLevelToLevel": {"obj_groups": "apple", "target_level": 1},
}

# The sentence each pinned task produces, verbatim from get_ep_meta on the pinned build
# and identical across seeds, including the upstream wording.
NOVEL_INSTRUCTIONS = {
    "PnPObjectsShelfToCounter": (
        "pick the tomato from the tiered shelf and place it in the counter"
    ),
    "PnPObjectsTieredBasketToCounter": (
        "pick the apple from the tiered basket and place it in the counter"
    ),
    "PnPObjectsShelfLevelToLevel": (
        "pick the banana from the tiered shelf and place it on the level #2 of the the tiered shelf"
    ),
    "PnPObjectsTieredBasketLevelToLevel": (
        "pick the apple from the tiered basket and place it on the level #2 of the "
        "the tiered basket"
    ),
}

# Accepted by main on 2026-11-22: check_task green on the reviewed seed and a human
# read every entry against its split definition in docs/instruct_design.md.
ACCEPTED_SPLITS = frozenset({"semantic", "spatial", "rebind", "motion", "composition", "novel"})


def entries(split):
    entries = []
    for name, row in PROPOSALS.items():
        if row["split"].lower() != split:
            continue
        paired = split in ("semantic", "spatial", "rebind", "composition")
        for v in ("A", "B") if paired else ("A",):
            plan = (
                event_order(specification(name), v)
                if split == "composition"
                else ["environment_success"]
            )
            entries.append(
                SuiteEntry(
                    entry_id=f"robocasa-gr1-{name}-{v}",
                    platform="robocasa_gr1",
                    track="instruct",
                    split=split,
                    base_task=name if split == "novel" else row["mother"].split(" + ")[0],
                    task=NOVEL_TASKS.get(name, name),
                    task_kwargs=dict(NOVEL_GOALS.get(name, {}))
                    if split == "novel"
                    else {"variant": v},
                    factor=FACTORS.get(split),
                    factor_tags=[] if split == "novel" else ["candidate"],
                    acceptance="accepted" if split in ACCEPTED_SPLITS else "candidate",
                    seeds=list(SEEDS),
                    instruction=NOVEL_INSTRUCTIONS[name]
                    if name in NOVEL_INSTRUCTIONS
                    else row["instruction_" + v.lower()].split("（")[0],
                    counterfactual_group=name if paired else None,
                    reference_plan=[
                        PlanStep(
                            subtask=p,
                            predicate=p if p == "environment_success" else "sequence_" + p,
                        )
                        for p in plan
                    ],
                    novel_audit=NovelAudit(
                        tier="task", nearest_seen_task=row["mother"].split("：")[-1].split("（")[0]
                    )
                    if split == "novel"
                    else None,
                    heldout_tasks=list(dict.fromkeys((name, NOVEL_TASKS.get(name, name))))
                    if split == "novel"
                    else [],
                    notes=("Motion B is same-goal guidance." if split == "motion" else ""),
                )
            )
    return entries
