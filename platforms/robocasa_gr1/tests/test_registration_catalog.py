"""Registration and placement ordering checks without simulator assets."""

from collections import Counter
from types import SimpleNamespace

import pytest

from platforms.robocasa_gr1.adapter import RoboCasaGR1Adapter
from platforms.robocasa_gr1.tasks import SOLVERS
from platforms.robocasa_gr1.tasks.catalog import (
    NOVEL_TASKS,
    PROPOSALS,
    event_requirements,
    specification,
)
from platforms.robocasa_gr1.tasks.sequence import OrderedEvents
from xsteer.schema.suite import Suite
from xsteer.suite_builder import collect_entries


def test_candidate_suite_collection():
    assert len(PROPOSALS) == 36
    entries = collect_entries("robocasa_gr1")
    assert Counter(e.split.value for e in entries) == {
        "composition": 12,
        "motion": 6,
        "novel": 6,
        "rebind": 12,
        "semantic": 12,
        "spatial": 12,
    }
    assert {e.task for e in entries} == set(SOLVERS)
    assert {e.task for e in entries} == {NOVEL_TASKS.get(name, name) for name in PROPOSALS}
    Suite(platform="robocasa_gr1", suite_version="dev", entries=entries)
    for entry in entries:
        assert set(entry.seeds).isdisjoint(range(5))
        if entry.split.value == "novel":
            assert entry.task in entry.heldout_tasks
            assert entry.base_task in entry.heldout_tasks
            assert entry.novel_audit and not entry.novel_audit.solvable_verified
        if entry.split.value in ("motion", "novel"):
            assert entry.counterfactual_group is None


@pytest.mark.parametrize("name", [n for n, r in PROPOSALS.items() if r["split"] == "Composition"])
def test_order_cannot_be_recovered_from_wrong_final_state(name):
    spec = specification(name)
    a = event_requirements(spec, "A")
    b = event_requirements(spec, "B")
    monitor = OrderedEvents(a)
    for event in a:
        monitor.observe([event])
    assert monitor.complete
    other = OrderedEvents(b)
    other.restore(monitor.snapshot())
    assert other.failed and not other.complete
    simultaneous = OrderedEvents(a)
    simultaneous.observe(a)
    assert simultaneous.failed
    wrong = OrderedEvents(a)
    wrong.observe([next(iter(b))])
    for event in a:
        wrong.observe([event])
    assert wrong.failed and not wrong.complete


def test_independent_closures_can_follow_the_second_placement():
    spec = specification("GR1_composition_cup_then_bottle")
    monitor = OrderedEvents(event_requirements(spec, "A"))
    monitor.observe(["place_cup"])
    monitor.observe(["place_cup", "place_bottle", "close_drawer"])
    monitor.observe(["place_bottle", "close_cabinet", "close_drawer"])
    assert monitor.complete


def test_registration_retains_official_novel_classes():
    robocasa = pytest.importorskip("robocasa")
    if not hasattr(robocasa, "Tabletop"):
        pytest.skip("Requires isolated GR1 fork")
    from robosuite.environments.base import REGISTERED_ENVS

    from platforms.robocasa_gr1.tasks import register_tasks

    original = {n: REGISTERED_ENVS[n] for n, r in PROPOSALS.items() if r["split"] == "Novel"}
    register_tasks()
    register_tasks()
    assert set(SOLVERS) <= REGISTERED_ENVS.keys()
    assert all(REGISTERED_ENVS[n] is cls for n, cls in original.items())
    for mother, variant in NOVEL_TASKS.items():
        assert issubclass(REGISTERED_ENVS[variant], original[mother])
    for name in set(SOLVERS) - original.keys():
        assert len(REGISTERED_ENVS[name].__doc__.strip().splitlines()) == 3


def test_official_novel_score_uses_native_predicate_immediately():
    entry = next(e for e in collect_entries("robocasa_gr1") if e.task == "PutAllObjectsInBasket")
    adapter = RoboCasaGR1Adapter()
    native_success = False
    adapter.env = SimpleNamespace(_check_success=lambda: native_success)
    assert not adapter.check_success(entry)["success"]

    native_success = True
    assert adapter.check_success(entry)["success"]
