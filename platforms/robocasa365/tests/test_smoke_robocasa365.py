"""Build a registered suite entry in the installed simulator."""

import numpy as np
import pytest

pytest.importorskip("robocasa")

from platforms.robocasa365 import tasks  # noqa: E402
from platforms.robocasa365.adapter import CENTER, RoboCasa365Adapter  # noqa: E402
from xsteer.suite_builder import build_suite  # noqa: E402


def test_two_mugs_reset():
    adapter = RoboCasa365Adapter()
    entries = build_suite(adapter.name, "dev").entries
    entry = next(entry for entry in entries if entry.task == "TwoMugsToCabinet")
    assert entry.task in tasks.SOLVERS
    try:
        obs = adapter.reset(entry, entry.seeds[0])
        assert obs[f"{CENTER}_image"].shape == (256, 256, 3)
        np.testing.assert_array_equal(obs[f"{CENTER}_image"], adapter.frame())
        assert "object-state" not in obs
        assert not any(key.startswith("mug_") for key in obs)
        state = adapter.privileged_state()
        assert state.ee_pose["main"].shape == (7,)
        assert np.linalg.norm(state.ee_pose["main"][3:]) == pytest.approx(1)
        assert 0 <= state.gripper["main"] <= 1
        assert set(state.cameras) == set(adapter.capabilities.cameras)
        assert {"mug_left", "mug_right"} <= state.object_pose.keys()
        assert not adapter.check_success(entry)["success"]
        adapter.reset(entry, entry.seeds[0])
        repeated = adapter.privileged_state()
        for name, pose in state.object_pose.items():
            np.testing.assert_array_equal(pose, repeated.object_pose[name])
        snapshot = adapter.get_state()
        obs = adapter.step(adapter.noop_action())
        np.testing.assert_array_equal(obs[f"{CENTER}_image"], adapter.frame())
        tasks.SOLVERS[entry.task](adapter, entry)
        assert adapter.check_success(entry)["success"]
        adapter.set_state(snapshot)
        assert not adapter.check_success(entry)["success"]
    finally:
        if adapter.env is not None:
            adapter.env.close()
