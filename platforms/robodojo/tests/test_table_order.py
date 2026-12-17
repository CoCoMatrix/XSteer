import hashlib
import json
from itertools import permutations
from pathlib import Path

import pytest

from platforms.robodojo.predicates import PREDICATES
from platforms.robodojo.tasks import SOLVERS, TASKS
from platforms.robodojo.tasks._table_order import (
    ITEMS,
    OrganizationHistory,
    instruction,
    position_is_still,
    validate_order,
)
from platforms.robodojo.tests.seeds50_checks import (
    asset_paths,
    check_ab,
    check_assets,
    check_pinned,
    load,
)
from platforms.robodojo.variants.instruct.semantic import build_organize_table

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("order", list(permutations(ITEMS)))
def test_all_orders_and_counterfactual_restore(order):
    history = OrganizationHistory()
    stable = set()
    for item in order:
        history.update(stable | {item}, stable)
        stable.add(item)
        history.update(stable, stable)
    snapshot = history.snapshot()
    assert history.evaluate(order)["order_valid"]
    assert not history.evaluate(order[::-1])["order_valid"]
    assert snapshot == history.snapshot()
    restored = OrganizationHistory()
    restored.restore(snapshot)
    assert restored.evaluate(order) == history.evaluate(order)
    assert not restored.evaluate(order[::-1])["order_valid"]


def test_overlap_and_wrong_order_cannot_be_repaired_by_rehanging():
    history = OrganizationHistory()
    history.update(set(ITEMS), set())
    for i in range(4):
        history.update(set(ITEMS), set(ITEMS[: i + 1]))
    assert not history.evaluate(ITEMS)["order_valid"]
    history.update(set(), set())
    for item in ITEMS:
        history.update({item}, {item})
    assert not history.evaluate(ITEMS)["order_valid"]


def test_transient_arrival_and_snapshot_isolation():
    history = OrganizationHistory()
    history.update({"keyboard"}, set())
    snapshot = history.snapshot()
    history.update(set(), set())
    assert not history.events
    snapshot["events"]["keyboard"] = (1, 2)
    assert not history.events
    with pytest.raises(ValueError):
        history.update(set(), {"mouse"})


def test_stability_requires_full_window_and_current_position():
    samples = [[0, 0, 1]] * 31
    assert position_is_still(samples, [0, 0, 1], 31)
    assert not position_is_still(samples[:30], [0, 0, 1], 31)
    assert not position_is_still(samples, [0.003, 0, 1], 31)
    assert not position_is_still(samples, [float("nan"), 0, 1], 31)


def test_suite_and_registered_plan_predicates():
    a, b = build_organize_table()
    assert a.task == b.task == "organize_table_semantic"
    assert TASKS[a.task] == "organize_table" and callable(SOLVERS[a.task])
    check_ab(a, b)
    assert a.instruction == instruction(ITEMS)
    assert b.instruction == instruction(ITEMS[::-1])
    for entry in (a, b):
        assert all(p.predicate in PREDICATES for p in entry.reference_plan)
    with pytest.raises(ValueError):
        validate_order(["mouse"] * 4)


@pytest.mark.parametrize("seed", [0, 1])
def test_pinned_layouts_only_have_documented_clearance_change_and_assets_complete(seed):
    sources = json.loads((ROOT / "env/layouts/organize_table_semantic.sources.json").read_text())
    row = next(r for r in sources["layouts"] if r["pilot_seed"] == seed)
    raw = (ROOT / f"env/layouts/organize_table_semantic/{seed}.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == row["layout_sha256"]
    layout = json.loads(raw)
    original = json.loads(raw)
    if seed == 1:
        change = row["changes"][0]
        assert len(row["changes"]) == 1
        assert change["path"] == "Rigid.alarm.0.default_pos.0"
        assert change["after"] == pytest.approx(change["before"] - 0.12)
        assert original["Rigid"]["alarm"][0]["default_pos"][0] == change["after"]
        original["Rigid"]["alarm"][0]["default_pos"][0] = change["before"]
    else:
        assert not row["changes"]
        assert hashlib.sha256(raw).hexdigest() == row["source_sha256"]
    canonical = json.dumps(original, sort_keys=True, separators=(",", ":")).encode()
    assert hashlib.sha256(canonical).hexdigest() == row["source_canonical_sha256"]
    manifest = json.loads((ROOT / "env/assets-organize-table-semantic.json").read_text())
    paths = {r["rfilename"] for r in manifest["files"]}
    for kind in ("Rigid", "Geometry"):
        for category, records in layout[kind].items():
            if category == "camera_stand":
                continue
            for r in records:
                prefix = f"Assets/Object/RoboDojo/{kind}/{category}/{r['category_idx']:05d}/"
                assert all(
                    prefix + filename in paths for filename in ("object.usdz", "metadata.json")
                )


def test_every_a_seed_layout_has_the_four_items_and_complete_assets():
    a, _ = build_organize_table()
    check_pinned("organize_table_semantic", a.seeds)
    assert 10 not in a.seeds  # official organize_table_10 is the Imitate demo layout
    paths = asset_paths("assets-organize-table-semantic.json")
    for seed in a.seeds:
        layout = load("organize_table_semantic", seed)
        labels = {
            r["label"] for kind in ("Rigid", "Geometry") for rs in layout[kind].values() for r in rs
        }
        assert set(ITEMS) <= labels
        check_assets(layout, paths)
