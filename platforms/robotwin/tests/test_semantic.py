"""CPU checks for category identity, geometry and split isolation."""

import importlib.util

import numpy as np
import pytest

from platforms.robotwin.tasks.catalog import HELDOUT_TASKS, TASKS
from xsteer.schema.suite import LeakageError, assert_no_leakage
from xsteer.suite_builder import build_suite


def test_suite_identity_and_no_false_pairs():
    suite = build_suite("robotwin", "dev")
    suite.entries = [e for e in suite.entries if e.split.value == "semantic"]
    assert [e.entry_id for e in suite.entries] == [f"RT-SEM-{i:03}" for i in range(1, 7)]
    assert all(
        e.counterfactual_group is None and e.seeds == [100000, 100001] for e in suite.entries
    )
    assert len({e.base_task for e in suite.entries}) == 6
    assert suite.entries[3].instruction.startswith(
        "Place the padlock flat in the center of the pad"
    )
    assert "original side" in suite.entries[4].instruction
    with pytest.raises(LeakageError):
        assert_no_leakage([HELDOUT_TASKS[0]], suite)


@pytest.mark.skipif(importlib.util.find_spec("trimesh") is None, reason="trimesh not installed")
def test_assets_are_real_compound_geometry(tmp_path):
    from platforms.robotwin.tasks.assets import meshes, prepare

    hashes = []
    for _, _, _, category, _, _ in TASKS:
        parts = meshes(category)
        assert len(parts) > 5
        assert all(m.is_watertight and m.volume > 0 for m, c in parts)
        _, data = prepare(category, tmp_path)
        _, again = prepare(category, tmp_path)
        assert data == again
        lo, hi = np.array(data["bounds_m"])
        assert np.all(hi - lo > 0.015) and np.all(hi - lo < 0.25)
        hashes.append(data["sha256"])
    assert len(set(hashes)) == 6


def test_registry_does_not_import_simulator():
    import subprocess
    import sys

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from platforms.robotwin.variants.instruct.semantic import build; "
            'build(); assert "sapien" not in sys.modules',
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
