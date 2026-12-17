import hashlib
import json
from pathlib import Path

import pytest

from platforms.robodojo.tasks import SOLVERS, TASKS
from platforms.robodojo.tasks._coin_selection import color_labels, instruction, validate_color
from platforms.robodojo.tests.seeds50_checks import (
    asset_paths,
    check_ab,
    check_assets,
    check_pinned,
    load,
)
from platforms.robodojo.variants.instruct.semantic import build_deposit_coin

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("color", ["gold", "silver"])
def test_instruction_selection(color):
    text = instruction(color)
    assert f"only the {color}-colored coin" in text
    assert "original holder" in text
    assert validate_color(color) == color


def test_color_assignment_swaps_across_seeds():
    assert color_labels(0) == {"gold": "coin0", "silver": "coin1"}
    assert color_labels(1) == {"gold": "coin1", "silver": "coin0"}
    for seed in range(2, 230):  # roles alternate with seed parity; pilots 0 and 1 unchanged
        assert color_labels(seed) == color_labels(seed % 2)
    with pytest.raises(ValueError):
        validate_color("copper")
    with pytest.raises(ValueError):
        color_labels(-1)


def test_entries_share_scene_but_select_different_coins():
    a, b = build_deposit_coin()
    assert a.task == b.task == "deposit_coin_semantic"
    assert TASKS[a.task] == "deposit_coin" and callable(SOLVERS[a.task])
    check_ab(a, b)
    assert a.task_kwargs == {"layout_set": 0, "target_color": "gold"}
    assert b.task_kwargs == {"layout_set": 0, "target_color": "silver"}


@pytest.mark.parametrize("seed", [0, 1])
def test_layout_preserves_upstream_and_duplicates_geometry(seed):
    source = json.loads((ROOT / "env/layouts/deposit_coin_semantic.sources.json").read_text())[
        "layouts"
    ][seed]
    raw = (ROOT / f"env/layouts/deposit_coin_semantic/{seed}.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == source["layout_sha256"]
    layout = json.loads(raw)
    coins = layout["Rigid"]["coin"]
    holders = layout["Geometry"]["vertical_coin_stand"]
    assert len(coins) == len(holders) == 2
    for records in (coins, holders):
        a, b = records
        assert b["default_pos"][0] == pytest.approx(a["default_pos"][0] + 0.10)
        assert a["default_pos"][1:] == b["default_pos"][1:]
        for key in ("category", "category_idx", "default_ori", "scale", "physics", "visual"):
            assert a[key] == b[key]
        records.pop()
    canonical = json.dumps(layout, sort_keys=True, separators=(",", ":")).encode()
    assert hashlib.sha256(canonical).hexdigest() == source["source_canonical_sha256"]
    assert "Clutter" not in (ROOT / "env/assets-deposit-coin-semantic.json").read_text()


def test_every_a_seed_duplicates_the_coin_and_holder():
    a, _ = build_deposit_coin()
    check_pinned("deposit_coin_semantic", a.seeds)
    paths = asset_paths("assets-deposit-coin-semantic.json")
    golds = set()
    for seed in a.seeds:
        layout = load("deposit_coin_semantic", seed)
        coins = {r["label"]: r for r in layout["Rigid"]["coin"]}
        holders = {r["label"]: r for r in layout["Geometry"]["vertical_coin_stand"]}
        assert set(coins) == {"coin0", "coin1"}
        assert set(holders) == {"vertical_coin_stand", "silver_coin_stand"}
        assert coins["coin1"]["relative_plane"].startswith("silver_coin_stand/")
        for x, y in (
            (coins["coin0"], coins["coin1"]),
            (holders["vertical_coin_stand"], holders["silver_coin_stand"]),
        ):
            assert y["default_pos"][0] == pytest.approx(x["default_pos"][0] + 0.10)
            assert x["default_pos"][1:] == y["default_pos"][1:]
            for key in ("category", "category_idx", "default_ori", "scale", "physics", "visual"):
                assert x[key] == y[key]
        check_assets(layout, paths)
        golds.add(color_labels(seed)["gold"])
    assert golds == {"coin0", "coin1"}  # both holders carry the target across the A seeds
