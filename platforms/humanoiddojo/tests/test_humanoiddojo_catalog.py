"""Static checks of the HumanoidDojo scenes and entries (no simulator needed)."""

from __future__ import annotations

from collections import Counter

import pytest

from platforms.humanoiddojo.predicates import PREDICATES
from platforms.humanoiddojo.scenes import OFFICIAL, PLACE, SCENES
from platforms.humanoiddojo.tasks import SOLVERS
from xsteer.suite_builder import collect_entries


def test_forty_official_tasks():
    assert sorted(OFFICIAL) == sorted(f"{s}{i:02d}" for s in "HORI" for i in range(1, 11))
    assert len({o.internal for o in OFFICIAL.values()}) == 40


@pytest.mark.parametrize("group", sorted(SCENES))
def test_scene_references(group):
    scene = SCENES[group]
    assert scene.base_task in OFFICIAL or scene.embodiment == "g1_wuji"
    assert len(scene.conditions) >= 2 or scene.split == "standard"
    for name, cond in scene.conditions.items():
        for step in cond.steps:
            if step.kind in ("on", "in"):
                assert step.target in PLACE, (name, step)
                assert step.kind == PLACE[step.target][0], (name, step)
            elif step.kind == "via":
                assert step.region is not None
        assert not set(cond.keep) & {s.obj for s in cond.steps}
    signatures = [(c.steps, c.ordered, c.keep) for c in scene.conditions.values()]
    assert len(set(signatures)) == len(signatures)


def test_entries_valid():
    entries = collect_entries("humanoiddojo")
    ids = Counter(e.entry_id for e in entries)
    assert not [k for k, n in ids.items() if n > 1]
    for e in entries:
        assert e.task in SOLVERS
        for step in e.reference_plan:
            PREDICATES[step.predicate]  # noqa: B018  (raises KeyError when unknown)
    texts = Counter((e.base_task, e.instruction) for e in entries)
    assert not [k for k, n in texts.items() if n > 1]


def test_no_condition_repeats_within_a_mother_task():
    """The same request (steps, order, keep) on the same mother scene counts once."""
    seen = Counter()
    for scene in SCENES.values():
        for cond in scene.conditions.values():
            seen[(scene.base_task, cond.steps, cond.ordered, cond.keep)] += 1
    assert not [k for k, n in seen.items() if n > 1]
