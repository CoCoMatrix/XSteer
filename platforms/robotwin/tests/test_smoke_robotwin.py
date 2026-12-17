"""Smoke tests for robotwin. Run inside the platform environment; skipped elsewhere."""

import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("sapien")

from platforms.robotwin.adapter import RoboTwinAdapter  # noqa: E402
from xsteer.schema import load_suite  # noqa: E402

DEV_SUITE = Path(__file__).resolve().parents[3] / "suites" / "robotwin" / "dev.json"


def test_adapter_requires_an_explicit_root(monkeypatch):
    monkeypatch.delenv("ROBOTWIN_ROOT", raising=False)
    with pytest.raises(ValueError, match="ROBOTWIN_ROOT"):
        RoboTwinAdapter()


def test_reset_returns_state_in_conventions():
    if not os.environ.get("ROBOTWIN_ROOT") or not DEV_SUITE.exists():
        pytest.skip("RoboTwin checkout and development suite required")
    adapter = RoboTwinAdapter()
    try:
        entry = load_suite(DEV_SUITE).entries[0]
        obs = adapter.reset(entry, entry.seeds[0])
        for camera in obs["observation"].values():
            assert {"intrinsic_cv", "extrinsic_cv", "cam2world_gl"}.isdisjoint(camera)
        assert obs["observation"]["head_camera"]["rgb"].shape[-1] == 3
        state = adapter.privileged_state()
        assert set(state.ee_pose) == set(adapter.capabilities.arms)
        assert all(pose.shape == (7,) for pose in state.ee_pose.values())
        assert set(state.cameras) == set(adapter.capabilities.cameras)

        robot = adapter.env.robot
        assert not hasattr(robot.left_mplib_planner, "planner")
        command = adapter.noop_action()
        before = robot.get_left_arm_real_jointState()[0]
        command[0] += 0.04
        adapter.step(command)
        after = robot.get_left_arm_real_jointState()[0]
        assert abs(after - before) > 0.01
        assert np.isfinite(after)
        assert not hasattr(robot.left_mplib_planner, "planner")
    finally:
        adapter.close()
