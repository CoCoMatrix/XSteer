"""Public suite accounting and control isolation, without simulator imports."""

import subprocess
import sys
from collections import Counter
from pathlib import Path

from platforms.robotwin.variants.instruct.rebind import entries
from platforms.robotwin.variants.instruct.spatial import build
from xsteer.suite_builder import build_suite


def test_spatial_pairs_are_four_logical_tasks():
    tasks = build()
    assert len(tasks) == 8
    assert Counter(e.counterfactual_group for e in tasks) == {
        f"RT-SPA-{i:03}": 2 for i in range(1, 5)
    }
    for i in range(4):
        a, b = tasks[2 * i : 2 * i + 2]
        assert a.counterfactual_group == b.counterfactual_group
        assert a.task == b.task and a.seeds == b.seeds
        assert a.instruction != b.instruction
        assert {a.task_kwargs["condition"], b.task_kwargs["condition"]} == {"A", "B"}


def test_rebind_controls_do_not_become_ranked_tasks():
    suite = build_suite("robotwin", "dev")
    rebind = [e for e in suite.entries if e.split.value == "rebind"]
    assert {e.entry_id for e in rebind} == {f"RT-REB-{i:03}" for i in range(1, 9)} | {
        "RT-REB-007-S",
        "RT-REB-008-S",
    }
    assert Counter(e.counterfactual_group for e in rebind) == {
        **{f"robotwin-RB-P{i}": 2 for i in range(1, 4)},
        "robotwin-rgb_order": 2,
        "robotwin-size_order": 2,
    }
    all_entries = entries(True)
    for pair in ("RB-P1", "RB-P2", "RB-P3"):
        ranked = [e for e in rebind if e.counterfactual_group == f"robotwin-{pair}"]
        assert {e.task_kwargs["condition"] for e in ranked} == {"AD", "CB"}
        group = [e for e in all_entries if pair in e.factor_tags]
        assert {e.task_kwargs["condition"] for e in group} == {"AB", "CD", "AD", "CB"}
        assert len({e.task for e in group}) == 1
        assert len({tuple(e.seeds) for e in group}) == 1


def test_order_rebindings_pair_one_cross_with_the_seen_control():
    """The ranking mothers accept one order, so the reversed order is the cross binding."""
    suite = build_suite("robotwin", "dev")
    families = (("robotwin-rgb_order", "RT-REB-007"), ("robotwin-size_order", "RT-REB-008"))
    for group, cross_id in families:
        pair = {e.entry_id: e for e in suite.entries if e.counterfactual_group == group}
        cross, seen = pair[cross_id], pair[cross_id + "-S"]
        assert cross.split.value == "rebind" and seen.split.value == "rebind"
        assert cross.task_kwargs["condition"] == "B" and seen.task_kwargs["condition"] == "A"
        assert "cross" in cross.factor_tags and "control" in seen.factor_tags
        assert cross.task == seen.task and cross.seeds == seen.seeds
        assert cross.instruction != seen.instruction


def test_every_entry_carries_the_main_acceptance():
    suite = build_suite("robotwin", "dev")
    accepted = {e.entry_id for e in suite.entries if e.acceptance.value == "accepted"}
    assert accepted == {e.entry_id for e in suite.entries}
    assert len(accepted) == 43


def test_all_registry_builds_are_simulator_free():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from xsteer.suite_builder import build_suite; "
            "assert len(build_suite('robotwin','dev').entries)==43; "
            "assert 'sapien' not in sys.modules",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_explicit_step_budgets_are_shared_by_each_task_fixture():
    from xsteer.schema import load_suite

    suite = build_suite("robotwin", "dev")
    suite_path = Path(__file__).resolve().parents[3] / "suites/robotwin/dev.json"
    assert load_suite(suite_path) == suite
    assert all(entry.task_kwargs.get("step_budget", 0) > 0 for entry in suite.entries)
    for rows in (suite.entries, entries(True)):
        for task in {entry.task for entry in rows}:
            assert (
                len({entry.task_kwargs["step_budget"] for entry in rows if entry.task == task}) == 1
            )

    rebind = {entry.entry_id: entry.task_kwargs["step_budget"] for entry in entries()}
    assert rebind["RT-REB-001"] == rebind["RT-REB-002"] == 800
    assert rebind["RT-REB-005"] == rebind["RT-REB-006"] == 1700
