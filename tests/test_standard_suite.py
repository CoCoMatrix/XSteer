"""Standard reference suites (xsteer/standard.py) and the task-level comparison in report.py."""

import pytest

from xsteer.evaluate import load_suite
from xsteer.report import paired, split_summary
from xsteer.schema.suite import Split
from xsteer.standard import build_standard_suite, compared_variants, standard_id

VERSION = "v1.0-standard"
# platform -> (mother tasks, episodes per mother task)
STANDARD = {
    "libero": (18, 25),
    "robocasa365": (5, 25),
    "robocasa_gr1": (12, 10),
    "robodojo": (17, 25),
}


@pytest.mark.parametrize("platform", sorted(STANDARD))
def test_committed_standard_suite_matches_its_base(platform):
    committed = load_suite(platform, VERSION)
    assert committed.model_dump(mode="json") == build_standard_suite(platform, VERSION).model_dump(
        mode="json"
    )
    n_tasks, trials = STANDARD[platform]
    assert len(committed.entries) == n_tasks
    for entry in committed.entries:
        assert entry.split is Split.STANDARD and entry.task == entry.base_task
        assert entry.success_predicate is None and entry.instruction is None
        assert len(entry.eval_seeds) == trials


@pytest.mark.parametrize("platform", sorted(STANDARD))
def test_every_compared_variant_has_its_mother_task(platform):
    base = load_suite(platform, "v1.0")
    mothers = {e.entry_id for e in load_suite(platform, VERSION).entries}
    for entry in compared_variants(base):
        assert standard_id(platform, entry.base_task) in mothers, entry.entry_id
    assert not any(e.split in (Split.COMPOSITION, Split.NOVEL) for e in compared_variants(base))


def test_gr1_standard_covers_the_four_single_factor_splits():
    base = load_suite("robocasa_gr1", "v1.0")
    mothers = {e.base_task for e in load_suite("robocasa_gr1", VERSION).entries}
    covered = [e for e in compared_variants(base) if e.base_task in mothers]
    assert sorted({e.split.value for e in covered}) == ["motion", "rebind", "semantic", "spatial"]
    assert len(covered) == 24


def test_task_level_comparison_pairs_each_variant_with_its_mother():
    suite = load_suite("robocasa365", "v1.0")
    standard = load_suite("robocasa365", VERSION)
    variant = compared_variants(suite)[0]
    mother = standard_id("robocasa365", variant.base_task)
    row = {"system": {"s1": "m"}}
    rows = [
        {**row, "suite_version": "v1.0", "entry_id": variant.entry_id, "seed": s, "success": s < 5}
        for s in variant.eval_seeds
    ]
    std_rows = [
        {**row, "suite_version": VERSION, "entry_id": mother, "seed": s, "success": s < 15}
        for s in range(25)
    ]
    table = paired(suite, standard, rows, std_rows)["s1=m"]
    first = next(r for r in table if r["variant"] == variant.entry_id)
    assert first["variant_counts"] == [5, 25] and first["mother_counts"] == [15, 25]
    summary = split_summary([first], reps=200)
    assert summary[variant.split.value]["diff"] == pytest.approx(5 / 25 - 15 / 25)
    lo, hi = summary["all"]["ci"]
    assert lo <= -0.4 <= hi
    # variants without results on both sides are not averaged
    assert all(r["mother_counts"] == [15, 25] for r in table if r["mother"] == variant.base_task)
