"""Run against a real official task when the LIBERO platform is installed."""

import numpy as np
import pytest

pytest.importorskip("libero")
from platforms.libero.annotation import TRAIN  # noqa: E402

from platforms.libero.adapter import LiberoAdapter  # noqa: E402
from platforms.libero.variants.instruct.spatial import build  # noqa: E402


def test_official_reset_step_and_restore():
    entry = build()[0].model_copy(update={"task": next(iter(TRAIN)), "task_kwargs": {}})
    adapter = LiberoAdapter()
    try:
        observation = adapter.reset(entry, 71)
        assert observation["instruction"] == entry.instruction
        assert observation["image"].shape == (256, 256, 3)
        assert np.array_equal(observation["image"], adapter.frame())
        before = adapter.get_state()
        state = adapter.privileged_state()
        assert set(state.ee_pose) == set(adapter.capabilities.arms)
        assert set(state.cameras) == set(adapter.capabilities.cameras)
        assert np.isclose(np.linalg.norm(state.ee_pose["main"][3:]), 1)
        assert not adapter.check_success(entry)["success"]
        adapter.step(adapter.noop_action())
        adapter.set_state(before)
        for key, value in before.items():
            np.testing.assert_array_equal(adapter.get_state()[key], value)
    finally:
        adapter.close()


@pytest.mark.parametrize(
    "entry",
    [entry for entry in build() if entry.task == "XSteerTwoBowls"],
    ids=lambda entry: entry.task_kwargs["side"],
)
def test_reference_plan_targets_the_selected_real_bowl(entry):
    adapter = LiberoAdapter()
    try:
        for seed in entry.seeds:
            adapter.reset(entry, seed)
            assert entry.reference_plan[0].target_ids == [adapter.env.env.chosen]
            assert adapter.env.env.chosen in adapter.privileged_state().object_pose
    finally:
        adapter.close()


def test_restoring_gripper_command_preserves_the_next_noop():
    adapter = LiberoAdapter()
    try:
        adapter.reset(build()[0], 71)
        for _ in range(3):
            adapter.step(adapter.noop_action())
        saved = adapter.get_state()
        adapter.step(adapter.noop_action())
        expected = adapter.privileged_state().gripper["main"]
        rng = np.random.default_rng(0)
        for _ in range(15):
            adapter.step(np.r_[rng.uniform(-1, 1, 6), 1.0])
        adapter.set_state(saved)
        adapter.step(adapter.noop_action())
        assert adapter.privileged_state().gripper["main"] == pytest.approx(expected, abs=0.01)
    finally:
        adapter.close()
