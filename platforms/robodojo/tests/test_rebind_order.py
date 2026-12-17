"""CPU checks for the Rebind histories, catalog and suite entries (no Isaac)."""

import pytest

from platforms.robodojo.predicates import PREDICATES
from platforms.robodojo.tasks import SOLVERS, TASKS
from platforms.robodojo.tasks import _rebind_catalog as c
from platforms.robodojo.tasks._rebind_order import MilestoneHistory, validate_permutation
from platforms.robodojo.variants.instruct.rebind import build


def run(sequence):
    """Each step turns one more milestone on and keeps the earlier ones active."""
    history, active = MilestoneHistory(), set()
    history.update(active)
    for name in sequence:
        active.add(name)
        history.update(active)
    return history


def strikes(keys):
    history = MilestoneHistory()
    for k in keys:
        history.update({f"hit:{k}"})
        history.update(set())
    return history


def first_ok(history, order):
    return history.first_order(list(order))["order_valid"]


@pytest.mark.parametrize(
    ("trained", "orders"),
    [
        (
            [f"uncovered:{x}" for x in c.COVER_TRAINED],
            [[f"uncovered:{x}" for x in o] for o in c.COVER_ORDERS.values()],
        ),
        (list(c.TOAST_TRAINED), [list(o) for o in c.TOAST_ORDERS.values()]),
        (list(c.STORE_TRAINED), [list(o) for o in c.STORE_ORDERS.values()]),
    ],
)
def test_habit_fails_and_conditions_are_mutually_exclusive(trained, orders):
    a, b = orders
    habit = run(trained)
    assert not first_ok(habit, a) and not first_ok(habit, b)
    for own, peer in ((a, b), (b, a)):
        history = run(own)
        assert first_ok(history, own)
        assert not first_ok(history, peer)
        restored = MilestoneHistory()
        restored.restore(history.snapshot())
        assert first_ok(restored, own) and not first_ok(restored, peer)


def test_xylophone_strike_subsequences():
    a, b = (list(c.XYLO_ORDERS[k]) for k in ("right_to_left", "middle_left_then_right"))
    to_names = lambda keys: [f"hit:{k}" for k in keys]  # noqa: E731
    habit = strikes(c.XYLO_TRAINED)
    assert not habit.edge_subsequence(to_names(a))["order_valid"]
    assert not habit.edge_subsequence(to_names(b))["order_valid"]
    assert strikes(a).edge_subsequence(to_names(a))["order_valid"]
    assert not strikes(a).edge_subsequence(to_names(b))["order_valid"]
    assert strikes(b).edge_subsequence(to_names(b))["order_valid"]
    assert not strikes(b).edge_subsequence(to_names(a))["order_valid"]
    # extra strikes in between are tolerated, as in the native staged reward
    assert strikes([7, 7, 0, 6, 5, 4, 3, 2, 1, 0]).edge_subsequence(to_names(a))["order_valid"]
    # holding the mallet on one key is a single strike
    held = MilestoneHistory()
    for _ in range(3):
        held.update({"hit:7"})
    assert held.edges == [(1, "hit:7")]


def test_first_occurrence_is_immutable():
    history = run(["lever_down", "bread>=1", "bread>=2"])
    history.update(set())
    history.update({"bread>=1", "bread>=2", "lever_down"})
    assert first_ok(history, c.TOAST_ORDERS["press_first"])
    assert not first_ok(history, c.TOAST_TRAINED)


def test_missing_milestone_fails():
    assert not first_ok(run(["laptop_closed", "laptop_stored"]), c.STORE_ORDERS["laptop_first"])


def test_catalog_rules():
    for order in [*c.COVER_ORDERS.values(), *c.TABLE_ORDERS.values()]:
        assert len(set(order)) == len(order)
    trained_pairs = set(zip(c.TABLE_TRAINED, c.TABLE_TRAINED[1:], strict=False))
    for order in c.TABLE_ORDERS.values():
        assert not trained_pairs & set(zip(order, order[1:], strict=False))
        assert tuple(order) != tuple(reversed(c.TABLE_TRAINED))
    for pairing in c.SCREW_PAIRINGS.values():
        assert (
            sorted(a for a, _ in pairing)
            == sorted(b for _, b in pairing)
            == ["blue", "red", "white"]
        )
    with pytest.raises(ValueError):
        validate_permutation(("red", "red", "blue"), c.COVER_COLORS)


def test_instructions_use_trained_vocabulary():
    assert c.cover_instruction(c.COVER_TRAINED) == (
        "Cover the blocks from left to right, remember their colors, "
        "then uncover them in the order: "
        "red, green, and blue."
    )
    trained = (
        "Place the alarm clock on the drawer, put the figurine on the stand, "
        "place the mouse on the mouse pad, and push the keyboard into the frame."
    )
    for clause in c.TABLE_CLAUSES.values():
        assert clause in trained.lower() or clause.capitalize() in trained
    assert c.screw_instruction(c.SCREW_PAIRINGS["a"]) == (
        "Insert and tighten the blue screw into the white nut, the white screw into the blue nut, "
        "and the red screw into the red nut."
    )


# task -> pinned layout dir; Imitate demo layouts (official index) that must stay out of eval
PINNED = {
    "cover_blocks_rebind": "cover_blocks_rebind",
    "play_Xylophone_rebind": "play_Xylophone_rebind",
    "make_toast_rebind": "make_toast_rebind",
    "store_laptop_and_headphones_rebind": "store_laptop_and_headphones_rebind",
    "organize_table_rebind": "organize_table_semantic",
    "fasten_screws_rebind": "fasten_screws_rebind",
}
DEMO = {
    "cover_blocks_rebind": 2,
    "play_Xylophone_rebind": 2,
    "make_toast_rebind": 2,
    "store_laptop_and_headphones_rebind": 4,
    "organize_table_rebind": 10,
    "fasten_screws_rebind": 36,
}


def test_suite_entries():
    from platforms.robodojo.tests.seeds50_checks import (
        LAYOUTS,
        check_ab,
        check_pinned,
        records,
        sha,
    )

    entries = build()
    assert len(entries) == 12
    assert len({e.entry_id for e in entries}) == 12
    groups = {}
    for e in entries:
        assert e.split == "rebind" and e.task in TASKS and e.task in SOLVERS
        assert TASKS[e.task] == e.base_task
        groups.setdefault(e.counterfactual_group, []).append(e)
        for step in e.reference_plan:
            assert step.predicate in PREDICATES, step.predicate
    assert all(len(g) == 2 for g in groups.values()) and len(groups) == 6
    assert len({e.instruction for e in entries}) == 12
    for a, b in (sorted(g, key=lambda e: e.entry_id) for g in groups.values()):
        assert a.entry_id.endswith("-a") and b.entry_id.endswith("-b") and a.task == b.task
        check_ab(a, b)
        folder = PINNED[a.task]
        assert all((LAYOUTS / folder / f"{s}.json").is_file() for s in a.seeds)
        check_pinned(folder, a.seeds)
        rows = records(folder)
        if (
            folder == a.task and a.task != "fasten_screws_rebind"
        ):  # pinned official copies, seed = file index
            assert {int(p.stem) for p in (LAYOUTS / folder).glob("*.json")} == set(a.seeds)
            for s in a.seeds:
                assert sha((LAYOUTS / folder / f"{s}.json").read_bytes()) == rows[s]["sha256"]
                assert rows[s]["source"].endswith(f"/{a.base_task}_{s}.json")
            assert DEMO[a.task] not in a.seeds
        elif a.task == "fasten_screws_rebind":
            assert all(rows[s]["official_index"] != DEMO[a.task] for s in a.seeds if s in rows)
        else:
            assert DEMO[a.task] not in a.seeds
