"""Turn the scenes of one split into suite entries: one per condition."""

from __future__ import annotations

from platforms.robolab.scenes import SCENES
from platforms.robolab.spec import Step
from xsteer.schema.suite import PlanStep, Split, SuiteEntry, Track

# RoboLab scenes have no reset randomisation, so one seed covers the scene; the evaluation
# protocol repeats episodes on it.
SEEDS = [0]
VERB = {
    "in": "put {obj} in {target}",
    "on": "put {obj} on {target}",
    "left": "place {obj} left of {target}",
    "right": "place {obj} right of {target}",
    "front": "place {obj} in front of {target}",
    "behind": "place {obj} behind {target}",
    "out": "take {obj} out of {target}",
}


def _subtask(step: Step) -> str:
    return step.text or VERB[step.kind].format(
        obj=step.obj.replace("_", " "), target=step.target.replace("_", " ")
    )


def build_split(split: str) -> list[SuiteEntry]:
    entries = []
    for scene in SCENES.values():
        if scene.split != split:
            continue
        group = f"robolab-{scene.group.lower()}"
        for name, cond in scene.conditions.items():
            entries.append(
                SuiteEntry(
                    entry_id=f"{group}-{name.lower()}",
                    platform="robolab",
                    track=Track.INSTRUCT,
                    split=Split(split),
                    base_task=scene.base_task,
                    task=scene.task,
                    task_kwargs={"group": scene.group, "condition": name},
                    factor=scene.factor,
                    factor_tags=[f"design:{scene.group}", *scene.tags],
                    seeds=SEEDS,
                    instruction=cond.instruction,
                    counterfactual_group=group,
                    reference_plan=[
                        PlanStep(
                            subtask=_subtask(step),
                            target_ids=[step.obj, step.target],
                            predicate=f"event:{step.key}",
                        )
                        for step in cond.steps
                    ],
                    notes=scene.design_note,
                )
            )
    return entries
