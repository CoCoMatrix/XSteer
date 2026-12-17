"""Static checks of the DexSuite scenes and entries (no simulator needed)."""

from __future__ import annotations

from collections import Counter

import pytest

from platforms.dexsuite.scenes import SCENES
from platforms.dexsuite.spec import EMBODIMENT_NAMES
from xsteer.suite_builder import collect_entries

KINDS_ON_MARKERS = {"place", "push", "lift"}


@pytest.mark.parametrize("group", sorted(SCENES))
def test_scene_references(group):
    scene = SCENES[group]
    objects = {o.name for o in scene.objects}
    markers = {m.name for m in scene.markers}
    blocks = {b.name for b in scene.blocks}
    regions = {r.name for r in scene.regions}
    assert len(objects) == len(scene.objects), "object names repeat"
    assert len(scene.conditions) >= 2, "a counterfactual group needs two conditions"
    for name, cond in scene.conditions.items():
        for step in cond.steps:
            assert step.obj in objects | {"tcp"}, (name, step)
            if step.kind in KINDS_ON_MARKERS:
                assert set(step.target.split("|")) <= markers, (name, step)
            elif step.kind == "via":
                assert step.target in regions, (name, step)
            elif step.kind == "reach":
                assert step.target in markers | objects, (name, step)
            else:
                assert step.target in objects, (name, step)
            assert step.obj not in cond.keep, f"{name}: the moved object is also kept"
        assert set(cond.avoid) <= blocks
        assert set(cond.never_reach) <= markers
        assert not (set(cond.keep) - objects)
        movable = {o.name for o in scene.objects if not o.fixed}
        assert set(cond.keep) <= movable
    # Conditions of one group must ask for different things.
    signatures = [(c.steps, c.ordered) for c in scene.conditions.values()]
    assert len(set(signatures)) == len(signatures)


def test_conditions_unique_across_groups():
    seen = Counter()
    for scene in SCENES.values():
        for cond in scene.conditions.values():
            seen[(scene.base_task, cond.instruction)] += 1
    assert not [k for k, n in seen.items() if n > 1]


def test_motion_scenes_name_a_primitive():
    for scene in SCENES.values():
        if scene.split == "motion":
            assert scene.primitive in {"grasp", "trajectory", "height"}, scene.group
            assert all(any(s.kind == "via" for s in c.steps) for c in scene.conditions.values()), (
                scene.group
            )


def test_entries():
    entries = collect_entries("dexsuite")
    ids = [e.entry_id for e in entries]
    assert len(ids) == len(set(ids))
    expected = sum(len(s.conditions) * len(s.embodiments) for s in SCENES.values())
    assert len(entries) == expected
    groups: dict[str, list] = {}
    for entry in entries:
        groups.setdefault(entry.counterfactual_group, []).append(entry)
        assert entry.task_kwargs["gripper"] in EMBODIMENT_NAMES
        assert entry.instruction
    for members in groups.values():
        assert len({tuple(e.seeds) for e in members}) == 1
        assert len({e.task for e in members}) == 1
        assert len({e.task_kwargs["gripper"] for e in members}) == 1
