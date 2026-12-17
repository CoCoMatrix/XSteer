"""Turn the scenes of one split into suite entries: one per condition and embodiment."""

from __future__ import annotations

from platforms.dexsuite.scenes import SCENES
from platforms.dexsuite.spec import EMBODIMENT_NAMES, Step
from xsteer.schema.suite import PlanStep, Split, SuiteEntry, Track

SEEDS = [0, 1, 2, 3, 4]
VERB = {
    "place": "place {obj} on {target}",
    "push": "push {obj} to {target}",
    "lift": "lift {obj} to {target}",
    "in": "put {obj} in {target}",
    "on": "put {obj} on {target}",
    "stack": "stack {obj} on {target}",
    "reach": "move the hand to {target}",
    "via": "move {obj} through {target}",
}


def _subtask(step: Step) -> str:
    return step.text or VERB[step.kind].format(obj=step.obj, target=step.target)


def build_split(split: str) -> list[SuiteEntry]:
    entries = []
    for scene in SCENES.values():
        if scene.split != split:
            continue
        for gripper in scene.embodiments:
            emb = EMBODIMENT_NAMES[gripper]
            group = f"dexsuite-{scene.group.lower()}-{emb}"
            for name, cond in scene.conditions.items():
                tags = [f"embodiment:{emb}", f"design:{scene.group}"]
                if scene.primitive:
                    tags.insert(0, scene.primitive)
                entries.append(
                    SuiteEntry(
                        entry_id=f"{group}-{name.lower()}",
                        platform="dexsuite",
                        track=Track.INSTRUCT,
                        split=Split(split),
                        base_task=scene.base_task,
                        task=scene.task,
                        task_kwargs={"condition": name, "gripper": gripper},
                        factor=scene.factor,
                        factor_tags=tags,
                        seeds=SEEDS,
                        instruction=cond.instruction,
                        counterfactual_group=group,
                        reference_plan=[
                            PlanStep(
                                subtask=_subtask(step),
                                target_ids=[t for t in (step.obj, step.target) if t != "tcp"],
                                predicate=f"event:{step.key}",
                            )
                            for step in cond.steps
                        ],
                        notes=scene.design_note,
                    )
                )
    return entries
