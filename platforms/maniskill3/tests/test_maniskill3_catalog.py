"""Static checks of the ManiSkill3 scenes and entries (no simulator needed)."""

from __future__ import annotations

from collections import Counter

import pytest

from platforms.maniskill3.scenes import SCENES
from xsteer.suite_builder import collect_entries

KINDS_ON_MARKERS = {"place", "push", "lift", "reach"}
MOTHERS = {
    "PickCube-v1",
    "StackCube-v1",
    "StackPyramid-v1",
    "PlaceSphere-v1",
    "PushCube-v1",
    "PullCube-v1",
}


@pytest.mark.parametrize("group", sorted(SCENES))
def test_scene_references(group):
    scene = SCENES[group]
    assert scene.base_task in MOTHERS
    objects = {o.name for o in scene.objects}
    bins = {o.name for o in scene.objects if o.fixed}
    markers = {m.name for m in scene.markers}
    walls = {w.name for w in scene.walls}
    regions = {r.name for r in scene.regions}
    assert len(objects) == len(scene.objects), "object names repeat"
    assert len(scene.conditions) == 2, "a counterfactual group has two conditions"
    for name, cond in [*scene.conditions.items(), ("prior", None)]:
        steps = cond.steps if cond else scene.prior
        for step in steps:
            assert step.obj in objects | {"tcp"}, (name, step)
            assert step.obj not in bins, (name, step)
            if step.kind in KINDS_ON_MARKERS:
                assert set(step.target.split("|")) <= markers, (name, step)
            elif step.kind == "via":
                assert step.target in regions, (name, step)
            elif step.kind == "in":
                assert step.target in bins, (name, step)
            elif step.kind == "grasp":
                assert step.target in {"left_end", "right_end"}, (name, step)
            else:
                assert step.target in objects - bins, (name, step)
        if cond is None:
            continue
        assert set(cond.avoid) <= walls
        assert set(cond.keep) <= objects - bins
        assert not {s.obj for s in cond.steps} & set(cond.keep), f"{name}: moved and kept"
    signatures = [(c.steps, c.ordered) for c in scene.conditions.values()]
    assert len(set(signatures)) == len(signatures), "the two conditions ask the same"


def test_instructions_unique():
    """No two conditions on the same mother task ask the same thing.

    One instruction may recur on different mother tasks: "put the red cube in the bin" breaks
    the PlaceSphere habit (which object goes in) and the StackCube habit (where the red cube goes).
    """
    seen = Counter(
        (s.base_task, c.instruction) for s in SCENES.values() for c in s.conditions.values()
    )
    assert not [k for k, n in seen.items() if n > 1]


def test_motion_scenes_name_a_primitive():
    for scene in SCENES.values():
        if scene.split == "motion":
            assert scene.primitive in {"grasp", "trajectory", "height"}, scene.group
            assert all(
                any(s.kind in {"via", "grasp"} for s in c.steps) for c in scene.conditions.values()
            ), scene.group


def test_entries():
    entries = collect_entries("maniskill3")
    ids = [e.entry_id for e in entries]
    assert len(ids) == len(set(ids))
    assert len(entries) == sum(len(s.conditions) for s in SCENES.values())
    groups: dict[str, list] = {}
    for entry in entries:
        groups.setdefault(entry.counterfactual_group, []).append(entry)
        assert entry.instruction
    for members in groups.values():
        assert len(members) == 2
        assert len({e.task for e in members}) == 1
