"""Static checks of the RoboLab groups and entries (no simulator needed)."""

from __future__ import annotations

from collections import Counter

import pytest

from platforms.robolab.objects import SCENE_OBJECTS
from platforms.robolab.scenes import SCENES
from platforms.robolab.spec import KINDS
from xsteer.suite_builder import collect_entries


@pytest.mark.parametrize("group", sorted(SCENES))
def test_scene_references(group):
    scene = SCENES[group]
    objects = set(SCENE_OBJECTS[scene.usda])
    assert len(scene.conditions) >= 2, "a counterfactual group needs two conditions"
    goals = []
    for name, cond in scene.conditions.items():
        assert cond.steps, name
        for step in (*cond.steps, *cond.forbid):
            assert step.kind in KINDS, (name, step)
            assert step.obj in objects and step.target in objects, (name, step)
            assert step.obj != step.target, (name, step)
        goals.append(tuple(s.key for s in cond.steps))
    assert len(set(goals)) == len(goals), "two conditions share the same goal"


def test_entries():
    entries = collect_entries("robolab")
    ids = Counter(e.entry_id for e in entries)
    assert not [i for i, n in ids.items() if n > 1]
    assert {e.task_kwargs["group"] for e in entries} == set(SCENES)
