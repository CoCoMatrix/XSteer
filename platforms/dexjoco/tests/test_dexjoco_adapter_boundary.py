"""CPU checks for v1.1 quaternion actions and cached native outcomes."""

from types import SimpleNamespace

import numpy as np
import pytest

from platforms.dexjoco.adapter import TASK_CLASSES, DexJoCoAdapter


def test_all_official_task_constructors_are_listed():
    assert len(TASK_CLASSES) == 11
    assert sum(t.startswith("bimanual_") for t in TASK_CLASSES) == 5


def test_hold_preserves_per_arm_quaternion_order():
    adapter = DexJoCoAdapter()
    state = np.arange(46, dtype=float)
    adapter.env = SimpleNamespace(action_space=SimpleNamespace(shape=(46,)))
    adapter.observation = {"agent_pos": state}
    result = adapter.noop_action()
    np.testing.assert_array_equal(result, state)
    result[0] = -10
    assert state[0] == 0


def test_bad_action_rejected_before_simulation():
    adapter = DexJoCoAdapter()
    adapter.env = SimpleNamespace(action_space=SimpleNamespace(shape=(23,)))
    with pytest.raises(ValueError, match="quaternion"):
        adapter.step(np.zeros(22))
    with pytest.raises(ValueError, match="quaternion"):
        adapter.step(np.full(23, np.nan))


def test_native_success_is_read_only():
    adapter = DexJoCoAdapter()
    adapter.entry = SimpleNamespace(task="water_plant", success_predicate=None)
    adapter.info = {"is_success": True}
    assert adapter.check_success(adapter.entry)["success"]
    with pytest.raises(NotImplementedError, match="flange"):
        adapter.privileged_state()


def test_policy_observation_excludes_privileged_task_info():
    adapter = DexJoCoAdapter()
    adapter.entry = SimpleNamespace(instruction="Place the glasses")
    adapter.observation = {"agent_pos": np.zeros(23), "pixels": {}}
    adapter.info = {"is_success": False, "object_position": [0.1, 0.2, 0.3]}
    observation = adapter._observation()
    assert set(observation) == {"agent_pos", "pixels", "instruction"}
    assert adapter.info["object_position"] == [0.1, 0.2, 0.3]
