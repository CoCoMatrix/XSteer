import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from platforms.libero.adapter import LiberoAdapter
from platforms.libero.tasks import TASK_BDDL, TASK_CONFIGURE


def test_bddl_only_registered_task_needs_no_configurator(monkeypatch, tmp_path):
    module = ModuleType("libero.libero")
    module.get_libero_path = lambda kind: str(tmp_path)
    wrapper = ModuleType("libero.libero.envs.env_wrapper")
    env = SimpleNamespace(reset=lambda: {"ready": True})
    wrapper.ControlEnv = lambda **kwargs: SimpleNamespace(env=env, close=lambda: None)
    monkeypatch.setitem(sys.modules, "libero.libero", module)
    monkeypatch.setitem(sys.modules, "libero.libero.envs.env_wrapper", wrapper)
    monkeypatch.setitem(TASK_BDDL, "RegisteredOnly", lambda: tmp_path / "custom.bddl")
    monkeypatch.delitem(TASK_CONFIGURE, "RegisteredOnly", raising=False)
    monkeypatch.setattr(LiberoAdapter, "policy_observation", lambda self, obs: obs)
    adapter = LiberoAdapter()
    assert adapter.reset(SimpleNamespace(task="RegisteredOnly", task_kwargs={}), 7) == {
        "ready": True
    }
    adapter.close()


def test_registered_task_receives_parameters_and_uses_native_success(monkeypatch, tmp_path):
    module = ModuleType("libero.libero")
    module.get_libero_path = lambda kind: str(tmp_path)
    wrapper = ModuleType("libero.libero.envs.env_wrapper")
    env = SimpleNamespace(reset=lambda: {"ready": True})
    wrapper.ControlEnv = lambda **kwargs: SimpleNamespace(
        env=env, close=lambda: None, check_success=lambda: env.side == "right"
    )
    monkeypatch.setitem(sys.modules, "libero.libero", module)
    monkeypatch.setitem(sys.modules, "libero.libero.envs.env_wrapper", wrapper)
    monkeypatch.setitem(TASK_BDDL, "Custom", lambda: tmp_path / "custom.bddl")
    monkeypatch.setitem(
        TASK_CONFIGURE, "Custom", lambda e, kwargs: setattr(e, "side", kwargs["side"])
    )
    monkeypatch.setattr(LiberoAdapter, "policy_observation", lambda self, obs: obs)
    entry = SimpleNamespace(task="Custom", task_kwargs={"side": "right"}, success_predicate=None)
    adapter = LiberoAdapter()
    adapter.reset(entry, 7)
    assert adapter.check_success(entry) == {"success": True, "rubric": {}}
    adapter.close()


def test_policy_observation_and_action_chunk_follow_adapter_contract():
    adapter = LiberoAdapter()
    adapter.entry = SimpleNamespace(instruction="move the bowl")
    raw = {
        "agentview_image": np.arange(18, dtype=np.uint8).reshape(2, 3, 3),
        "robot0_eye_in_hand_image": np.zeros((2, 3, 3), dtype=np.uint8),
        **{
            k: np.zeros(n)
            for k, n in (
                ("robot0_joint_pos", 7),
                ("robot0_gripper_qpos", 2),
                ("robot0_eef_pos", 3),
                ("robot0_eef_quat", 4),
            )
        },
        "privileged_object_positions": "must not reach policy",
    }
    actions = []
    raw["robot0_eef_quat"] = np.array([0.1, 0.2, 0.3, 0.9])

    def step(action):
        actions.append(action.copy())
        return raw, 0, False, {}

    adapter.env = SimpleNamespace(step=step)
    obs = adapter.step(np.stack([adapter.noop_action(), np.ones(7)]))
    assert len(actions) == 2
    np.testing.assert_array_equal(actions[0], np.zeros(7))
    np.testing.assert_array_equal(obs["image"], raw["agentview_image"][::-1])
    assert set(obs) == {"instruction", "image", "wrist_image", "proprio"}
    np.testing.assert_array_equal(obs["proprio"]["robot0_eef_quat"], [0.9, 0.1, 0.2, 0.3])
    np.testing.assert_array_equal(raw["robot0_eef_quat"], [0.1, 0.2, 0.3, 0.9])
    for invalid in (np.zeros(6), np.zeros((0, 7)), np.zeros((1, 6))):
        with pytest.raises(ValueError, match="7D OSC"):
            adapter.step(invalid)
