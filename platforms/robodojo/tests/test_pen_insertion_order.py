from copy import deepcopy

import pytest

from platforms.robodojo.tasks._pen_insertion_order import (
    PEN_TYPES,
    InsertionHistory,
    instruction,
    quiet_relative_poses,
    validate_order,
)

CATEGORIES = {"target0": "pen", "target1": "pen", "target2": "oil_pen", "target3": "oil_pen"}


def test_pose_stability_rejects_drift_rotation_and_live_state_edits():
    import math

    pose = [0, 0, 0, 1, 0, 0, 0]
    samples = [pose[:] for _ in range(30)]
    assert quiet_relative_poses(samples, pose, 30)
    assert not quiet_relative_poses(samples[:-1], pose, 30)
    assert not quiet_relative_poses(samples, [0.004, 0, 0, 1, 0, 0, 0], 30)
    assert not quiet_relative_poses(samples, [0, 0, 0, math.cos(0.04), 0, 0, math.sin(0.04)], 30)
    assert quiet_relative_poses(samples, [0, 0, 0, -1, 0, 0, 0], 30)
    samples[15][0] = 0.005
    assert not quiet_relative_poses(samples, pose, 30)


def sample(history, labels=(), hand="right", count=2):
    for _ in range(count):
        history.update(labels, labels, hand)


def complete(order=PEN_TYPES, hand="right"):
    history = InsertionHistory(CATEGORIES, stable_ticks=2)
    sample(history, hand=hand)
    placed = []
    for category in order:
        for label in CATEGORIES:
            if CATEGORIES[label] == category:
                placed.append(label)
                sample(history, placed, hand)
    return history


@pytest.mark.parametrize("order", [PEN_TYPES, PEN_TYPES[::-1]])
@pytest.mark.parametrize("hand", ["left", "right"])
def test_positive_both_orders_and_hands(order, hand):
    history = complete(order, hand)
    result = history.evaluate(order)
    assert result["filled_in_order"]
    assert result["event_count"] == 4
    sample(history, CATEGORIES, None)
    assert history.evaluate(order)["filled_in_order"]
    assert not history.evaluate(order[::-1])["filled_in_order"]


def test_no_holder_pickup_cannot_be_repaired_after_filling():
    history = InsertionHistory(CATEGORIES, 2)
    sample(history, ["target0", "target1"], None)
    sample(history, CATEGORIES, None)
    sample(history, CATEGORIES)
    assert history.evaluate(PEN_TYPES)["holder_picked_up"]
    assert not history.evaluate(PEN_TYPES)["filled_in_order"]


def test_holder_must_be_ready_before_first_entry():
    history = InsertionHistory(CATEGORIES, 2)
    sample(history, ["target0"])
    assert not history.evaluate(PEN_TYPES)["order_valid"]


def test_putting_down_holder_early_is_not_erased_by_picking_it_up_again():
    history = InsertionHistory(CATEGORIES, 2)
    sample(history)
    sample(history, ["target0"])
    sample(history, ["target0"], None)
    sample(history, ["target0", "target1"])
    sample(history, CATEGORIES)
    assert any("holder_released" in v for v in history.evaluate(PEN_TYPES)["violations"])


def test_other_hand_cannot_silently_replace_holding_hand():
    history = InsertionHistory(CATEGORIES, 2)
    sample(history, hand="right")
    sample(history, ["target0"], "left")
    assert not history.evaluate(PEN_TYPES)["order_valid"]


def test_simultaneous_categories_fail():
    history = InsertionHistory(CATEGORIES, 2)
    sample(history)
    sample(history, CATEGORIES)
    assert not history.evaluate(PEN_TYPES)["filled_in_order"]


def test_same_type_is_free_order_but_still_one_pen_at_a_time():
    history = InsertionHistory(CATEGORIES, 2)
    sample(history)
    sample(history, ["target0", "target1"])
    assert any("overlapping_insertions" in v for v in history.evaluate(PEN_TYPES)["violations"])
    history = InsertionHistory(CATEGORIES, 2)
    sample(history)
    placed = []
    for label in ["target1", "target0", "target3", "target2"]:
        placed.append(label)
        sample(history, placed)
    assert history.evaluate(PEN_TYPES)["filled_in_order"]


def test_slow_future_pen_cannot_hide_early_arrival():
    history = InsertionHistory(CATEGORIES, 2)
    sample(history)
    history.update(["target0", "target1", "target2"], ["target0", "target1"], "right")
    history.update(["target0", "target1", "target2"], ["target0", "target1"], "right")
    sample(history, CATEGORIES)
    assert not history.evaluate(PEN_TYPES)["filled_in_order"]


def test_missing_or_removed_pen_is_not_complete():
    history = complete()
    sample(history, ["target0", "target1", "target2"], None)
    assert not history.evaluate(PEN_TYPES)["filled_in_order"]


def test_snapshot_queries_pure_restore_goal_independent():
    history = complete()
    before = deepcopy(history.snapshot())
    for _ in range(5):
        assert history.evaluate(PEN_TYPES)["filled_in_order"]
    assert history.snapshot() == before
    target = InsertionHistory(CATEGORIES, 2)
    empty = target.snapshot()
    target.restore(before)
    assert not target.evaluate(PEN_TYPES[::-1])["filled_in_order"]
    target.restore(empty)
    assert target.events == []
    assert not target.evaluate(PEN_TYPES)["holder_picked_up"]


def test_ambiguous_configuration_fails_and_instruction_keeps_holder_sequence():
    with pytest.raises(ValueError):
        validate_order(["pen", "pen"])
    with pytest.raises(ValueError):
        InsertionHistory({"target0": "pen"}, 2)
    text = instruction(PEN_TYPES)
    assert text.index("ordinary writing") < text.index("highlight passages")
    assert "First pick up the pen holder" in text
    assert "Finally put the filled holder upright on the table" in text


def test_suite_pair_has_holder_stages_and_unchanged_pilot_layouts():
    import hashlib
    import json
    from pathlib import Path

    from platforms.robodojo.tests.seeds50_checks import (
        asset_paths,
        check_ab,
        check_assets,
        check_pinned,
        load,
    )
    from platforms.robodojo.variants.instruct.semantic import build_fill_pen_holder
    from xsteer.suite_builder import build_suite

    entries = build_fill_pen_holder()
    assert len(entries) == 2
    check_ab(*entries)
    assert entries[0].instruction != entries[1].instruction
    assert (
        entries[0].task_kwargs["category_order"] == entries[1].task_kwargs["category_order"][::-1]
    )
    assert all(len(e.reference_plan) == 4 for e in entries)
    assert {e.entry_id for e in entries} <= {
        e.entry_id for e in build_suite("robodojo", "dev").entries
    }
    directory = Path(__file__).parents[1] / "env/layouts/fill_pen_holder_semantic"
    sources = json.loads(directory.with_suffix(".sources.json").read_text())
    for source in sources["layouts"]:
        data = (directory / f"{source['pilot_seed']}.json").read_bytes()
        assert hashlib.sha256(data).hexdigest() == source["sha256"]
        layout = json.loads(data)
        actual = {
            r["label"]: r["category"] for records in layout["Rigid"].values() for r in records
        }
        assert actual == {**CATEGORIES, "pen_holder": "pen_holder"}
    check_pinned("fill_pen_holder_semantic", entries[0].seeds)
    paths = asset_paths("assets-fill-pen-holder-semantic.json")
    for seed in entries[0].seeds:
        layout = load("fill_pen_holder_semantic", seed)
        rigid = [r for records in layout["Rigid"].values() for r in records]
        pens = [r for r in rigid if r["category"] in PEN_TYPES]
        assert len(pens) == 4 and {r["category"] for r in pens} == set(PEN_TYPES)
        assert any(r["label"] == "pen_holder" for r in rigid)
        check_assets(layout, paths)
