"""Smoke tests for dexjoco. Run inside the platform environment; skipped elsewhere."""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("dexjoco")

from platforms.dexjoco.adapter import DexJoCoAdapter  # noqa: E402
from xsteer.schema import load_suite  # noqa: E402

DEV_SUITE = Path(__file__).resolve().parents[3] / "suites" / "dexjoco" / "dev.json"


def test_adapter_instantiates():  # P1
    DexJoCoAdapter()


@pytest.mark.parametrize("task", ["TwoFoods", "OrderedIpad"])
def test_reset_returns_state_in_conventions(task):  # P2
    if not DEV_SUITE.exists():
        pytest.skip("suites/dexjoco/dev.json not built yet")
    # Synthetic offsets test the coordinate conversion only; these are not
    # calibrated grasp centres and must never be used for dataset annotation.
    offsets = {"left": [0.01, 0.02, 0.03], "right": [0.04, -0.02, 0.01]}
    adapter = DexJoCoAdapter(render_mode="on_demand", grasp_center_palm_m=offsets)
    entry = next(e for e in load_suite(DEV_SUITE).entries if e.task == task)
    try:
        adapter.reset(entry, entry.seeds[0])
        state = adapter.privileged_state()
        assert set(state.ee_pose) == set(adapter.capabilities.arms)
        assert all(pose.shape == (7,) for pose in state.ee_pose.values())
        assert set(state.cameras) == set(adapter.capabilities.cameras)
        for arm in adapter.capabilities.arms:
            name = "allegro_palm" if arm == "main" else f"allegro_palm_{arm}"
            side = "right" if arm == "main" else arm
            palm = adapter.env.model.body(name).id
            expected = (
                adapter.env.data.xpos[palm]
                + adapter.env.data.xmat[palm].reshape(3, 3) @ offsets[side]
            )
            np.testing.assert_allclose(state.ee_pose[arm][:3], expected)
    finally:
        adapter.close()
