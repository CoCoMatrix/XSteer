"""Smoke tests for robodojo. Run inside the platform environment; skipped elsewhere."""

from pathlib import Path

import pytest

pytest.importorskip("isaacsim")

from platforms.robodojo.adapter import RoboDojoAdapter  # noqa: E402
from xsteer.schema import load_suite  # noqa: E402

DEV_SUITE = Path(__file__).resolve().parents[3] / "suites" / "robodojo" / "dev.json"


def test_adapter_instantiates():  # P1
    RoboDojoAdapter()


def test_reset_returns_state_in_conventions():  # P2
    if not DEV_SUITE.exists():
        pytest.skip("suites/robodojo/dev.json not built yet")
    adapter = RoboDojoAdapter()
    entry = load_suite(DEV_SUITE).entries[0]
    adapter.reset(entry, entry.seeds[0])
    state = adapter.privileged_state()
    assert set(state.ee_pose) == set(adapter.capabilities.arms)
    assert all(pose.shape == (7,) for pose in state.ee_pose.values())
    assert set(state.cameras) == set(adapter.capabilities.cameras)
