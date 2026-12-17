import pytest

from platforms.robodojo.tasks._spatial_order import FirstDoneHistory, extreme, side_order

XS = {"a": -0.3, "b": -0.1, "c": 0.2}


def test_side_order_and_extreme():
    assert side_order(XS, "left") == ["a", "b", "c"]
    assert side_order(XS, "right") == ["c", "b", "a"]
    assert extreme(XS, "right", 2) == ["c", "b"]
    with pytest.raises(ValueError):
        side_order(XS, "front")


def run(sequence, stable=2):
    history = FirstDoneHistory(XS, stable)
    for done in sequence:
        history.update(done)
    return history


def test_left_to_right_passes_left_and_fails_right():
    h = run([{"a"}, {"a"}, {"a", "b"}, {"a", "b"}, {"a", "b", "c"}, {"a", "b", "c"}])
    assert h.evaluate(side_order(XS, "left"))["order_ok"]
    assert not h.evaluate(side_order(XS, "right"))["order_ok"]


def test_incomplete_and_transient_items_do_not_count():
    h = run([{"a"}, {"a"}, {"b"}, {"a", "b"}, {"a", "b"}])
    result = h.evaluate(side_order(XS, "left"))
    assert not result["order_ok"] and "c" not in result["done_tick"]
    # "b" first holds at ticks 3-4; it counts once it held for two ticks.
    assert result["done_tick"]["b"] == 4


def test_first_done_tick_is_kept_after_disturbance():
    h = run([{"c"}, {"c"}, set(), {"b"}, {"b", "c"}, {"a", "b", "c"}, {"a", "b", "c"}])
    assert h.evaluate(side_order(XS, "right"))["order_ok"]


def test_snapshot_restore_round_trip_and_mismatch():
    h = run([{"a"}, {"a"}])
    other = FirstDoneHistory(XS, 2)
    other.restore(h.snapshot())
    assert other.done_tick == h.done_tick
    with pytest.raises(ValueError):
        FirstDoneHistory(XS, 3).restore(h.snapshot())


def test_spatial_suite_entries():
    from platforms.robodojo.variants.instruct.spatial import build

    entries = build()
    groups = {}
    for e in entries:
        assert e.split.value == "spatial" and e.instruction
        groups.setdefault(e.counterfactual_group, []).append(e)
    for members in groups.values():
        assert sorted(m.task_kwargs["start_side"] for m in members) == ["left", "right"]
        assert len({m.instruction for m in members}) == 2


def test_last_item_counts_at_query_without_mutating_history():
    h = run([{"a"}, {"a"}, {"a", "b"}, {"a", "b"}])
    before = h.snapshot()
    # "c" lands on the tick the episode ends; it holds at the query.
    assert h.evaluate(side_order(XS, "left"), done_now={"a", "b", "c"})["order_ok"]
    assert not h.evaluate(side_order(XS, "right"), done_now={"a", "b", "c"})["order_ok"]
    assert h.snapshot() == before
