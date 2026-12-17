"""CPU checks for the pour-chain Composition entries and layouts."""

import json
from pathlib import Path

import numpy as np

from platforms.robodojo.tasks import SOLVERS, TASKS
from platforms.robodojo.variants.instruct.composition import build

LAYOUTS = Path(__file__).resolve().parents[1] / "env/layouts"


def test_entries_chain_two_mothers():
    entries = build()
    assert len(entries) == 3
    for e in entries:
        assert e.split.value == "composition"
        assert e.base_task == "pour_liquid_into_cup"
        assert TASKS[e.task] == "pour_liquid_into_cup" and e.task in SOLVERS
        assert e.instruction.startswith("Pour the liquid from the bottle into the cup, then ")
        assert e.reference_plan[0].predicate == "composition_poured"


def test_layouts_keep_the_pour_scene_and_add_official_objects():
    for e in build():
        sources = json.loads((LAYOUTS / f"{e.task}.sources.json").read_text())
        for record in sources["layouts"]:
            seed = record["pilot_seed"]
            layout = json.loads((LAYOUTS / e.task / f"{seed}.json").read_text())
            labels = {
                r["label"]
                for kind in ("Rigid", "Geometry")
                for c in layout[kind].values()
                for r in c
            }
            assert {"bottle", "cup"} <= labels
            assert layout["Fluid"]["wuliangye"][0]["label"] == "wine"
            state = np.load(LAYOUTS / e.task / f"{seed}.state.npz")
            assert state["particles"].shape[1] == 3
            rigid = {r["label"] for c in layout["Rigid"].values() for r in c}
            assert {k.removeprefix("pose:") for k in state.files if k.startswith("pose:")} == rigid


def test_particle_column_keeps_count_and_spacing():
    from platforms.robodojo.tasks._pour_chain import _column

    pts = _column(6072, 0.003, 0.025)
    assert pts.shape == (6072, 3)
    assert np.all(np.hypot(pts[:, 0], pts[:, 1]) <= 0.025 + 1e-9)
    assert pts[:, 2].min() == 0.0
