"""Native impact history must survive a reset and preserve the next controls."""

import numpy as np
import pytest

pytest.importorskip("dexjoco")
from dexjoco.envs.hammer_nail import HammerNailEnv  # noqa: E402

from platforms.dexjoco.snapshot import capture, restore  # noqa: E402


def test_hammer_impact_history_survives_reset():
    env = HammerNailEnv(render_mode="none", action_format="quaternion")
    try:
        observation, info = env.reset(seed=0)
        action = observation["agent_pos"].copy()
        for _ in range(8):
            action[2] -= 0.005
            _, _, _, _, info = env.step(action)
        history = list(env.velocity_history)
        assert len(history) == 12 and any(value != 0 for value in history)
        snapshot = capture(env, info)
        expected = []
        for _ in range(3):
            *_, result = env.step(action)
            expected.append((env.data.qpos.copy(), list(env.velocity_history), result))
        env.reset(seed=3)
        restore(env, snapshot)
        assert env.velocity_history == history
        for qpos, velocities, result in expected:
            *_, actual = env.step(action)
            np.testing.assert_array_equal(env.data.qpos, qpos)
            assert env.velocity_history == velocities
            assert actual == result
    finally:
        env.close()
