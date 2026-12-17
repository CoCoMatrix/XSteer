import hashlib
import json
from itertools import permutations
from pathlib import Path

import pytest

from platforms.robodojo.predicates import PREDICATES
from platforms.robodojo.tasks import SOLVERS, TASKS
from platforms.robodojo.tasks._mug_order import (
    ROLES,
    HangHistory,
    handle_is_still,
    instruction,
    role_labels,
)
from platforms.robodojo.tests.seeds50_checks import (
    asset_paths,
    check_ab,
    check_assets,
    check_pinned,
    load,
)
from platforms.robodojo.variants.instruct.semantic import build_hang_mugs
from xsteer.platform import PrivilegedState

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("seed", [0, 1])
def test_replacement_preserves_every_original_layout_field_except_asset_physics(seed):
    sources = json.loads((ROOT / "env/layouts/hang_mugs_semantic.sources.json").read_text())
    source = next(row for row in sources["layouts"] if row["seed"] == seed)
    raw = (ROOT / f"env/layouts/hang_mugs_semantic/{seed}.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == source["layout_sha256"]
    layout = json.loads(raw)
    mugs = layout["Rigid"]["mug"]
    assert len(mugs) == 3
    target = next(row for row in mugs if row["label"] == "mug0")
    assert target["category_idx"] == 14
    assert target["physics"]["mass"] == 0.22
    assert target["physics"]["friction"] == 0.38
    target["category_idx"] = source["changes"]["old_asset"]
    target["physics"] = source["original_mug0_physics"]
    restored = json.dumps(layout, sort_keys=True, separators=(",", ":")).encode()
    assert hashlib.sha256(restored).hexdigest() == source["source_canonical_sha256"]


def test_entries_share_layouts_and_have_opposite_semantic_orders():
    entries = build_hang_mugs()
    assert len(entries) == 2
    check_ab(*entries)
    for entry, order in zip(entries, (ROLES, ROLES[::-1]), strict=True):
        assert entry.instruction == instruction(order)
        assert entry.task_kwargs == {"layout_set": 0, "mug_order": list(order)}
        assert TASKS[entry.task] == "hang_mugs"
        assert callable(SOLVERS[entry.task])
        assert all(s.predicate in PREDICATES for s in entry.reference_plan)


def test_every_a_seed_has_one_mug_per_role_and_the_pumpkin_swap():
    a, _ = build_hang_mugs()
    check_pinned("hang_mugs_semantic", a.seeds)
    paths = asset_paths("assets-hang-mugs-semantic.json")
    for seed in a.seeds:
        layout = load("hang_mugs_semantic", seed)
        assert set(role_labels(layout["Rigid"]["mug"])) == set(ROLES)
        mug0 = next(r for r in layout["Rigid"]["mug"] if r["label"] == "mug0")
        assert mug0["category_idx"] == 14
        assert (mug0["physics"]["mass"], mug0["physics"]["friction"]) == (0.22, 0.38)
        check_assets(layout, paths)


def test_asset_manifest_covers_every_scene_object_added_by_this_task():
    manifest = json.loads((ROOT / "env/assets-hang-mugs-semantic.json").read_text())
    paths = {row["rfilename"] for row in manifest["files"]}
    for seed in (0, 1):
        layout = json.loads((ROOT / f"env/layouts/hang_mugs_semantic/{seed}.json").read_text())
        for kind in ("Rigid", "Geometry"):
            for category, records in layout[kind].items():
                if category == "camera_stand":
                    continue  # Already supplied by the common platform assets.
                for record in records:
                    prefix = (
                        f"Assets/Object/RoboDojo/{kind}/{category}/{record['category_idx']:05d}/"
                    )
                    assert all(prefix + file in paths for file in ("metadata.json", "object.usdz"))
    assert all(row.get("lfs", {}).get("sha256") or row.get("blobId") for row in manifest["files"])


def test_final_plan_predicate_uses_ordered_task_result():
    entry = build_hang_mugs()[0]
    predicate = PREDICATES[entry.reference_plan[-1].predicate]
    state = PrivilegedState(
        t=0,
        ee_pose={},
        gripper={},
        cameras={},
        extras={"task_success": {"rubric": {"success": False}}},
    )
    assert not predicate(state, entry)
    state.extras["task_success"]["rubric"]["success"] = True
    assert predicate(state, entry)


@pytest.mark.parametrize("seed", [0, 1])
def test_role_identity_follows_asset_instead_of_layout_slot(seed):
    layout = json.loads((ROOT / f"env/layouts/hang_mugs_semantic/{seed}.json").read_text())
    records = [dict(r, category="mug") for r in layout["Rigid"]["mug"]]
    assert role_labels(records) == {
        "pumpkin": "mug0",
        "brown": "mug2" if seed == 0 else "mug1",
        "other": "mug1" if seed == 0 else "mug2",
    }


@pytest.mark.parametrize("order", list(permutations(ROLES)))
def test_history_is_goal_independent_and_only_requested_order_passes(order):
    history = HangHistory()
    stable = set()
    for role in order:
        history.update(stable | {role}, stable)
        stable.add(role)
        history.update(stable, stable)
    saved = history.snapshot()
    assert history.evaluate(order)
    assert not history.evaluate(order[::-1])
    # Reading a predicate cannot alter evidence, and snapshot doesn't contain a goal.
    assert history.snapshot() == saved
    restored = HangHistory()
    restored.restore(saved)
    assert restored.evaluate(order)
    assert not restored.evaluate(order[::-1])


def test_simultaneous_arrival_cannot_pass_by_settling_in_requested_order():
    history = HangHistory()
    history.update(set(ROLES), set())
    for i in range(3):
        history.update(set(ROLES), set(ROLES[: i + 1]))
    assert not history.evaluate(ROLES)
    assert not history.evaluate(ROLES[::-1])


def test_wrong_hang_is_not_erased_by_rehanging_in_order():
    history = HangHistory()
    history.update({"other"}, {"other"})
    history.update(set(), set())
    for role in ROLES:
        history.update({role}, {role})
    assert not history.evaluate(ROLES)


def test_transient_arrival_is_not_recorded_as_a_completed_hang():
    history = HangHistory()
    history.update({"other"}, set())
    history.update(set(), set())
    assert history.events == {}
    assert history.evaluate(ROLES)


def test_stability_uses_every_handle_point_and_includes_current_query():
    samples = [[[0.0, 0.0, 0.0], [0.02, 0.0, 0.0]]] * 31
    assert handle_is_still(samples, samples[0], 31)
    assert not handle_is_still(samples[:30], samples[0], 31)
    assert not handle_is_still(samples, [[0, 0, 0], [0.026, 0, 0]], 31)
    assert not handle_is_still(samples, [[float("nan"), 0, 0], [0.02, 0, 0]], 31)
