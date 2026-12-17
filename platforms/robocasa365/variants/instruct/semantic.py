"""Paired Semantic targets with a familiar-word apple control."""

from platforms.robocasa365.proposal_catalog import SEMANTIC_CATEGORIES
from platforms.robocasa365.wording import retract
from xsteer.schema.suite import PlanStep, Split, SuiteEntry, Track

# Accepted by main on 2026-11-22: check_task green, and a probe confirmed that each
# scene loads the named object (aigen category for novel, objaverse apple for the
# control) and that only the named object moves when solve succeeds.
ACCEPTED = {
    f"robocasa365-semantic-{category}-{target}"
    for category in SEMANTIC_CATEGORIES
    for target in ("novel", "apple")
}


def build():
    entries = []
    for category in SEMANTIC_CATEGORIES:
        for target in ("novel", "apple"):
            name = category if target == "novel" else "apple"
            object_id = "obj" if target == "novel" else "apple"
            entries.append(
                SuiteEntry(
                    entry_id=f"robocasa365-semantic-{category}-{target}",
                    platform="robocasa365",
                    track=Track.INSTRUCT,
                    split=Split.SEMANTIC,
                    base_task="PickPlaceCounterToCabinet",
                    task=f"PickPlaceCounterToCabinet_semantic_{category}",
                    task_kwargs={"target": target},
                    factor=f"target_category:{name}",
                    factor_tags=["candidate", f"role:{target}"],
                    seeds=[0, 1, 2, 3, 4],
                    instruction=retract(f"Put the {name} in the cabinet.", name),
                    counterfactual_group=f"robocasa365-semantic-{category}",
                    reference_plan=[
                        PlanStep(
                            subtask=f"pick the {name}", target_ids=[object_id], predicate="grasped"
                        ),
                        PlanStep(
                            subtask="place it in the cabinet",
                            target_ids=[object_id],
                            region="cabinet",
                            predicate="target_in_cabinet",
                        ),
                    ],
                    acceptance="accepted"
                    if f"robocasa365-semantic-{category}-{target}" in ACCEPTED
                    else "candidate",
                    notes="Apple is the familiar-word control for this pair.",
                )
            )
    return entries
