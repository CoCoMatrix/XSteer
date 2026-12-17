"""Order-sensitive contracts independent of simulator timing and rendering."""

from itertools import permutations

import pytest

from platforms.robodojo.tasks._sorting_order import (
    CATEGORIES,
    PlacementHistory,
    instruction,
    validate_order,
)
from platforms.robodojo.variants.instruct.semantic import build_classify_objects as build
from xsteer.suite_builder import build_suite

LABELS = {"p0": "pen", "p1": "pen", "c0": "action_camera", "v0": "toy_car"}
MAPPING = {"pen": "basket0", "action_camera": "basket1", "toy_car": "basket2"}


def settled(history, placements):
    for _ in range(history.stable_ticks):
        history.update(placements)


def execute(order):
    history = PlacementHistory(LABELS, stable_ticks=3)
    placements = {}
    for category in order:
        for label, value in LABELS.items():
            if category == value:
                placements[label] = MAPPING[category]
                settled(history, placements)
    return history


@pytest.mark.parametrize("execution", list(permutations(CATEGORIES)))
def test_all_six_orders_are_distinguished(execution):
    history = execute(execution)
    for goal in permutations(CATEGORIES):
        assert history.evaluate(goal)["sorted_in_order"] == (tuple(goal) == tuple(execution))


def test_wrong_order_remains_failed_after_correction_and_repeated_queries():
    history = execute(tuple(reversed(CATEGORIES)))
    before = history.snapshot()
    for _ in range(30):
        assert not history.evaluate(CATEGORIES)["sorted_in_order"]
    assert history.snapshot() == before
    settled(history, {})
    for category in CATEGORIES:
        placements = dict(history.settled)
        placements.update({label: MAPPING[c] for label, c in LABELS.items() if c == category})
        settled(history, placements)
    assert not history.evaluate(CATEGORIES)["sorted_in_order"]


def test_every_member_must_finish_before_next_category():
    history = PlacementHistory(LABELS, 2)
    settled(history, {"p0": "basket0"})
    settled(history, {"p0": "basket0", "c0": "basket1"})
    assert not history.evaluate(CATEGORIES)["order_valid"]


def test_simultaneous_final_state_is_not_an_ordered_trajectory():
    history = PlacementHistory(LABELS, 2)
    settled(history, {label: MAPPING[c] for label, c in LABELS.items()})
    assert not history.evaluate(CATEGORIES)["sorted_in_order"]


def test_early_arrival_cannot_hide_behind_slow_settling():
    history = PlacementHistory(LABELS, 2)
    all_positions = {label: MAPPING[c] for label, c in LABELS.items()}
    # All objects enter at once, but pens happen to settle before cameras/cars.
    history.update({}, all_positions)
    for c in CATEGORIES:
        placements = dict(history.settled)
        placements.update({label: MAPPING[c] for label, cat in LABELS.items() if cat == c})
        for _ in range(2):
            history.update(placements, all_positions)
    result = history.evaluate(CATEGORIES)
    assert all(result["category_complete"].values())
    assert not result["order_valid"]


def test_noop_transient_missing_and_removed_objects_do_not_succeed():
    history = PlacementHistory(LABELS, 3)
    settled(history, {})
    assert not history.evaluate(CATEGORIES)["sorted_in_order"]
    history.update({"p0": "basket0"})
    history.update({})
    assert not history.events
    history = execute(CATEGORIES)
    placements = dict(history.settled)
    del placements["p1"]
    history.update(placements)
    assert not history.evaluate(CATEGORIES)["sorted_in_order"]


def test_mixing_or_reassigning_baskets_is_rejected():
    history = PlacementHistory(LABELS, 1)
    history.update({"p0": "basket0", "p1": "basket1"})
    assert not history.evaluate(CATEGORIES)["order_valid"]
    history = PlacementHistory(LABELS, 1)
    history.update({"p0": "basket0", "p1": "basket0"})
    history.update({"p0": "basket0", "p1": "basket0", "c0": "basket0"})
    assert not history.evaluate(CATEGORIES)["order_valid"]


def test_snapshot_preserves_history_without_copying_goal():
    a = execute(CATEGORIES)
    snapshot = a.snapshot()
    b = PlacementHistory(LABELS, 3)
    b.restore(snapshot)
    assert b.evaluate(CATEGORIES)["sorted_in_order"]
    assert not b.evaluate(tuple(reversed(CATEGORIES)))["sorted_in_order"]
    b.events.clear()
    assert snapshot["events"]  # Owned deep copy.
    other = PlacementHistory({**LABELS, "p2": "pen"}, 3)
    with pytest.raises(ValueError, match="different scene"):
        other.restore(snapshot)


def test_category_order_validation_and_prompts():
    for order in ([], ["pen"] * 3, ["pen", "watch", "toy_car"]):
        with pytest.raises(ValueError, match="permutation"):
            validate_order(order)
    prompt = instruction(CATEGORIES)
    assert "photographs" in prompt and "wrist" not in prompt and "rabbit" not in prompt
    entries = build()
    from platforms.robodojo.tests.seeds50_checks import check_ab

    assert entries[0].task == entries[1].task == "classify_objects_semantic"
    check_ab(*entries)
    assert entries[0].instruction != entries[1].instruction
    suite_entries = build_suite("robodojo", "dev").entries
    assert len([e for e in suite_entries if e.task == "classify_objects_semantic"]) == 2


def test_layouts_have_the_declared_categories_and_unchanged_upstream_positions():
    import hashlib
    import json
    from pathlib import Path

    root = Path(__file__).parents[1] / "env/layouts/classify_objects_semantic"
    sources = json.loads(root.with_name("classify_objects_semantic.sources.json").read_text())
    for source in sources["layouts"]:
        data = (root / f"{source['pilot_seed']}.json").read_bytes()
        assert hashlib.sha256(data).hexdigest() == source["sha256"]
    from platforms.robodojo.tests.seeds50_checks import asset_paths, check_assets, check_pinned

    a, _ = build()
    check_pinned("classify_objects_semantic", a.seeds)
    paths = asset_paths("assets-classify-objects-semantic.json")
    for path in sorted(root.glob("*.json")):
        layout = json.loads(path.read_text())
        assert set(layout["Rigid"]) == set(CATEGORIES)  # exactly the three sorted categories
        assert all(layout["Rigid"][c] for c in CATEGORIES)
        labels = [r["label"] for rows in layout["Rigid"].values() for r in rows]
        assert len(labels) == len(set(labels))
        check_assets(layout, paths)
    assert {int(p.stem) for p in root.glob("*.json")} == set(a.seeds)
    for path in (root / "0.json", root / "1.json"):  # pilots: the original eight labelled objects
        layout = json.loads(path.read_text())
        assert sum(map(len, layout["Rigid"].values())) == 8
        assert {r["label"] for rows in layout["Rigid"].values() for r in rows} == {
            "cat0_0",
            "cat0_1",
            "cat0_2",
            "cat1_0",
            "cat1_1",
            "cat2_0",
            "cat2_1",
            "cat2_2",
        }
