from platforms.libero.tasks.instruct_catalog import ACTIVE, LAYOUTS, predicate_name
from xsteer.schema.suite import NovelAudit, PlanStep, SuiteEntry

# Accepted by main on 2026-11-23: check_task green on every registered seed, and the
# review images were read against each instruction and the mother task's scene.
ACCEPTED = {
    *(f"xsteer_composition_{n:03d}" for n in (1, 3, 6, 9, 10, 11)),
    "xsteer_motion_001",
    "xsteer_motion_005",
    "xsteer_motion_006",
    "xsteer_motion_008",
    "xsteer_motion_009",
    "xsteer_motion_010",
    # Accepted by main on 2026-11-24 from the review of the 48 Semantic / Spatial / Rebind
    # candidates: check_task green on seeds 1, 3, 5, 7, 9, and the initial and solved frames
    # were read against both instructions. The other candidates stay in the catalog only.
    *(f"xsteer_semantic_{n:03d}" for n in (1, 2, 7, 9, 11, 13, 14)),
    *(f"xsteer_spatial_{n:03d}" for n in (1, 3, 4, 6, 13, 16)),
    *(f"xsteer_rebind_{n:03d}" for n in (1, 2, 5, 12)),
}
# Conditions kept at review where only part of a scene was accepted.
CONDITIONS = {"xsteer_rebind_001": ("B",)}


def entries(split, catalog=ACTIVE):
    rows = []
    for name, scene in catalog.items():
        if scene["split"] != split or name not in ACCEPTED:
            continue
        prefix = "libero-" + name.removeprefix("xsteer_").replace("_", "-")
        conditions = {
            key: value
            for key, value in scene["conditions"].items()
            if key in CONDITIONS.get(name, scene["conditions"])
        }
        guard = LAYOUTS["scenes"][name].get("guard")
        seeds = [1, 3, 5, 7, 9]
        if guard and (issues := guard.get("diagnostics")):
            excluded = {index for indices in issues.values() for index in indices}
            seeds = [i for i in range(len(guard["poses"])) if i not in excluded][:5]
        for key, condition in conditions.items():
            tags = [scene["subtype"].lower().replace(" ", "_")]
            if guard:
                tags.append("grasp_point" if guard["kind"] == "grasp" else "trajectory")
            if scene["mixed_factors"]:
                tags.append("mixed_factor")
            plan = [
                PlanStep(
                    subtask=" ".join(goal).replace("_", " "),
                    target_ids=[goal[1]],
                    region=goal[2] if len(goal) == 3 else None,
                    predicate=predicate_name(goal),
                )
                for goal in condition["goals"]
            ]
            rows.append(
                SuiteEntry(
                    entry_id=f"{prefix}-{key.lower()}",
                    platform="libero",
                    track="instruct",
                    split=split.lower(),
                    base_task=scene["source_task"],
                    task=name,
                    heldout_tasks=[] if split == "Standard" else [name],
                    task_kwargs={"condition": key},
                    factor=None if split in {"Standard", "Novel"} else scene["subtype"],
                    novel_audit=NovelAudit(
                        tier="task", nearest_seen_task=ACTIVE[scene["parent_id"]]["source_task"]
                    )
                    if split == "Novel"
                    else None,
                    factor_tags=tags,
                    seeds=seeds,
                    counterfactual_group=name if len(conditions) > 1 else None,
                    instruction=condition["instruction"],
                    reference_plan=plan,
                    acceptance="accepted",
                )
            )
    return rows
