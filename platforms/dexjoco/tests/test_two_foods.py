"""Scene/score/snapshot checks; synthetic facts do not prove robot feasibility."""

import numpy as np
import pytest

pytest.importorskip("dexjoco")
pytest.importorskip("mujoco")

from platforms.dexjoco.snapshot import capture, restore
from platforms.dexjoco.tasks.two_foods import TwoFoodsEnv


def test_same_scene_and_counterfactual_history():
    env = TwoFoodsEnv(condition="A", render_mode="none")
    try:
        env.reset(seed=0)
        before = env.data.qpos.copy()
        env.condition = "B"
        env.reset(seed=0)
        np.testing.assert_array_equal(before, env.data.qpos)
        assert not env.rescore_history()["is_success"]
        env.condition = "A"
        env.food_history = [
            {"inside": [True, False], "lifted": False, "displacement": [0.3, 0.0]},
            {"inside": [True, False], "lifted": True, "displacement": [0.4, 0.0]},
        ]
        assert env.rescore_history()["is_success"]
        state = capture(env, env.rescore_history())
        env.condition = "B"
        env.reset(seed=4)
        _, info = restore(env, state)
        assert not info["is_success"]
        assert env.condition == "B"
        env.condition = "A"
        env.food_history[-1]["displacement"][1] = 0.021
        assert not env.rescore_history()["is_success"]
        env.food_history[-1]["displacement"][1] = 0.0
        env.food_history[-1]["inside"][1] = True
        assert not env.rescore_history()["is_success"]
        env.food_history = [state["env"]["food_history"][-1]]
        assert not env.rescore_history()["is_success"]  # no placement before lift
    finally:
        env.close()


def test_dynamics_and_settled_initial_failure():
    env = TwoFoodsEnv(condition="A", render_mode="none", randomize_dynamics=True)
    try:
        for seed in range(5):
            obs, _ = env.reset(seed=seed)
            for field in ("body_mass", "body_inertia"):
                values = getattr(env.model, field)
                np.testing.assert_array_equal(values[env.food_ids[0]], values[env.food_ids[1]])
            assert not any(env.facts()["inside"])
            for _ in range(10):
                obs, _, terminated, truncated, info = env.step(obs["agent_pos"])
                assert not info["is_success"] and not terminated and not truncated
    finally:
        env.close()
