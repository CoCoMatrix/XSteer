"""Turn scenes.py into suite entries: one per condition of each counterfactual group."""

from __future__ import annotations

from platforms.humanoiddojo.scenes import NAME, OFFICIAL, PLACE, SCENES
from platforms.humanoiddojo.spec import Step
from xsteer.schema.suite import PlanStep, Split, SuiteEntry, Track

SEEDS = [0, 1, 2, 3, 4]
EMBODIMENT = "g1_dex3"


def _subtask(step: Step) -> str:
    obj = NAME.get(step.obj, step.obj).removeprefix("the ")
    if step.kind in ("on", "in"):
        where = PLACE[step.target][1]
        if step.half:
            where = f"the {step.half} part of {where}"
        return f"put the {obj} {step.kind} {where}"
    if step.kind == "via":
        return f"carry the {obj} through the waypoint region"
    return step.kind


def build_split(split: str) -> list[SuiteEntry]:
    entries = []
    for scene in SCENES.values():
        if scene.split != split:
            continue
        group = f"humanoiddojo-{scene.group.lower()}"
        standard = split == "standard"
        for name, cond in scene.conditions.items():
            entries.append(
                SuiteEntry(
                    entry_id=group if standard else f"{group}-{name.lower()}",
                    platform="humanoiddojo",
                    track=Track.INSTRUCT,
                    split=Split(split),
                    base_task=f"hd_{scene.base_task.lower()}",
                    task=scene.task,
                    task_kwargs={"task": scene.base_task, "group": scene.group, "condition": name},
                    factor=None if standard else scene.factor,
                    factor_tags=[
                        f"embodiment:{scene.embodiment}",
                        f"design:{scene.group}",
                        f"scene:{scene.base_task[0]}",
                    ],
                    seeds=list(scene.seeds),
                    instruction=cond.instruction,
                    counterfactual_group=None if standard else group,
                    reference_plan=[
                        PlanStep(
                            subtask=_subtask(s),
                            target_ids=[t for t in (s.obj, s.target) if t],
                            predicate=f"event:{s.key}",
                        )
                        for s in cond.steps
                    ],
                    notes=f"prior: {scene.prior}. {scene.notes}".strip(),
                )
            )
    return entries


def build_standard() -> list[SuiteEntry]:
    out = build_split("standard")  # five-finger (Wuji) official tasks, scored by tasks/monitor.py
    for task, off in OFFICIAL.items():
        out.append(
            SuiteEntry(
                entry_id=f"humanoiddojo-std-{task.lower()}",
                platform="humanoiddojo",
                track=Track.INSTRUCT,
                split=Split.STANDARD,
                base_task=f"hd_{task.lower()}",
                task=f"hd_{task.lower()}",
                task_kwargs={"task": task},
                factor_tags=[
                    f"embodiment:{EMBODIMENT}",
                    f"scene:{task[0]}",
                    f"internal:{off.internal}",
                ],
                seeds=list(off.seeds),
                instruction=off.instruction,
                reference_plan=[
                    PlanStep(
                        subtask=off.instruction or task,
                        target_ids=list(off.objects),
                        predicate="native:outcome",
                    )
                ],
                notes=f"official HumanoidDojo Main task {task} (runtime id {off.internal}); "
                f"check_task goal: {off.goal}",
            )
        )
    return out
