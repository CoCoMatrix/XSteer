"""Shared checks for the 25-seed A entries and their pinned layouts (CPU only)."""

import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LAYOUTS = ROOT / "env/layouts"
PILOT = [0, 1]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def check_ab(a, b):
    """A: the pilot seeds first, 25 distinct seeds. B: the pilots, shared with A."""
    assert a.seeds[:2] == PILOT
    assert len(a.seeds) == len(set(a.seeds)) == 25
    assert b.seeds == PILOT
    assert set(b.seeds) <= set(a.seeds)
    assert a.counterfactual_group == b.counterfactual_group


def records(task):
    """seed -> record of the layouts added for the 25-seed entries."""
    rows = json.loads((LAYOUTS / f"{task}.seeds50.json").read_text())["layouts"]
    return {row["seed"]: row for row in rows}


def load(task, seed):
    return json.loads((LAYOUTS / task / f"{seed}.json").read_bytes())


def check_pinned(task, seeds):
    """Every non-pilot seed is recorded, unchanged since recording, and either a verbatim official
    copy, a recorded edit of one, or a recorded planar jitter of a pinned file."""
    rows = records(task)
    for seed in seeds:
        if seed in PILOT:
            continue
        row = rows[seed]
        raw = (LAYOUTS / task / f"{seed}.json").read_bytes()
        assert sha(raw) == row.get("layout_sha256", row.get("sha256")), (task, seed)
        if row.get("recipe") == "jitter":
            check_jitter(task, row, json.loads(raw))
        elif row.get("edit") is None and "source_sha256" in row:
            assert row["layout_sha256"] == row["source_sha256"], (task, seed)


def check_jitter(task, row, layout):
    """Only Rigid xy positions differ from the source; each moved 3-6 cm, as recorded, and stays in
    its native xlim/ylim; left-right order and side of the table centre are kept."""
    source_path = LAYOUTS / row["source"]
    assert sha(source_path.read_bytes()) == row["source_sha256"]
    source = json.loads(source_path.read_text())
    assert set(source) == set(layout)
    for kind in source:
        if kind != "Rigid":
            assert layout[kind] == source[kind], kind
    offsets = {o["label"]: (o["dx"], o["dy"]) for o in row["offsets"]}
    moved = set()
    assert set(source["Rigid"]) == set(layout["Rigid"])
    for cat, rows in source["Rigid"].items():
        for old, new in zip(rows, layout["Rigid"][cat], strict=True):
            assert {k: v for k, v in old.items() if k != "default_pos"} == {
                k: v for k, v in new.items() if k != "default_pos"
            }
            dx = new["default_pos"][0] - old["default_pos"][0]
            dy = new["default_pos"][1] - old["default_pos"][1]
            assert new["default_pos"][2] == old["default_pos"][2]
            rx, ry = offsets[new["label"]]
            assert abs(dx - rx) < 1e-5 and abs(dy - ry) < 1e-5
            assert 0.03 - 1e-5 <= math.hypot(dx, dy) <= 0.06 + 1e-5
            assert new["xlim"][0] <= new["default_pos"][0] <= new["xlim"][1]
            assert new["ylim"][0] <= new["default_pos"][1] <= new["ylim"][1]
            moved.add(new["label"])
    assert moved == set(offsets)

    def by_x(d):
        rows = sorted(
            (r for rs in d["Rigid"].values() for r in rs), key=lambda r: r["default_pos"][0]
        )
        return [r["label"] for r in rows], [r["default_pos"][0] > 0 for r in rows]

    assert by_x(layout) == by_x(source)


def asset_paths(*manifests):
    paths = set()
    for name in (*manifests, "assets-seeds50-rebind-semantic.json"):
        paths |= {r["rfilename"] for r in json.loads((ROOT / "env" / name).read_text())["files"]}
    return paths


def check_assets(layout, paths):
    for kind in ("Rigid", "Geometry"):
        for category, rows in layout[kind].items():
            if category == "camera_stand":
                continue  # supplied by the common platform assets
            for r in rows:
                prefix = f"Assets/Object/RoboDojo/{kind}/{category}/{r['category_idx']:05d}/"
                for file in ("object.usdz", "metadata.json"):
                    assert prefix + file in paths, prefix + file
