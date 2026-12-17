"""Adapter reset invariants with a minimal environment at the simulator boundary."""

from types import SimpleNamespace

import numpy as np

from platforms.robotwin.adapter import RoboTwinAdapter
from platforms.robotwin.variants.instruct.spatial import build


def test_reset_resamples_a_solved_peer_and_applies_the_entry_budget(tmp_path, monkeypatch):
    entries = {entry.entry_id: entry for entry in build()}
    entry, peer = entries["RT-SPA-004"], entries["RT-SPA-004-B"]
    config = tmp_path / "env_cfg/task_config/demo_clean.yml"
    embodiment = tmp_path / "assets/embodiments/aloha-agilex/config.yml"
    for path in (config, embodiment):
        path.parent.mkdir(parents=True)
        path.write_text("{}")

    opened, closed = [], []

    class Env:
        conditions = ("A", "B")

        def setup_demo(self, *, seed, condition, **kwargs):
            self.condition = condition
            self.seed = seed
            self.step_lim = 123
            self.evidence = SimpleNamespace(result=self.result)
            opened.append(self)

        def result(self, condition=None):
            return {"success": self.seed == 100021 and (condition or self.condition) == "B"}

        def close_env(self):
            closed.append(self)

        def set_instruction(self, instruction):
            pass

    adapter = RoboTwinAdapter(tmp_path)
    adapter._classes = {entry.task: Env}
    monkeypatch.setattr(adapter, "_policy_obs", lambda: adapter.env.seed)
    entry = entry.model_copy(update={"task_kwargs": {"condition": "A", "step_budget": 800}})
    peer = peer.model_copy(update={"task_kwargs": {"condition": "B", "step_budget": 800}})
    try:
        replacement = adapter.reset(entry, 100021)
        assert replacement != 100021
        assert len(opened) == 2 and closed == [opened[0]]
        assert adapter.seed == 100021 and adapter.env.step_lim == 800
        assert adapter.reset(peer, 100021) == replacement
        assert not adapter.check_success(peer)["success"]
        assert adapter.reset(peer, 100000) == 100000
    finally:
        adapter.close()


def test_snapshot_restores_native_stage_and_removes_later_tool_events(tmp_path):
    """A future tap or stapler success must not leak into a restored initial state."""
    adapter = RoboTwinAdapter(tmp_path)
    adapter.entry, adapter.seed = SimpleNamespace(task="Motion_press_stapler"), 100000
    physics = {"qpos": np.zeros(2)}
    env = SimpleNamespace(
        scene=SimpleNamespace(
            physx_system=SimpleNamespace(pack=lambda: physics, unpack=lambda state: None)
        ),
        evidence=SimpleNamespace(env=None, fingers={}, steps=0, restored_contacts=None),
        robot=SimpleNamespace(
            left_entity=SimpleNamespace(get_active_joints=lambda: []),
            left_gripper_val=0.0,
            right_gripper_val=1.0,
        ),
        take_action_cnt=0,
        eval_success=False,
        plan_success=True,
        stage_success_tag=False,
    )
    adapter.env = env
    state = adapter.get_state()
    env.stage_success_tag = True
    env.evidence.steps = 300
    env.evidence.head_tap = True
    adapter.set_state(state)
    assert not env.stage_success_tag
    assert env.evidence.steps == 0
    assert not hasattr(env.evidence, "head_tap")
    assert not adapter.success_window_elapsed(10)
    env.evidence.steps = 125
    assert adapter.success_window_elapsed(1)


def test_composition_snapshot_restores_native_checker_origin(tmp_path):
    adapter = RoboTwinAdapter(tmp_path)
    adapter.entry, adapter.seed = SimpleNamespace(task="Composition_drawer"), 100000
    component = SimpleNamespace(origin_z=0.74, stage_success_tag=False)
    adapter.env = SimpleNamespace(
        scene=SimpleNamespace(
            physx_system=SimpleNamespace(pack=lambda: b"physics", unpack=lambda state: None)
        ),
        evidence=SimpleNamespace(env=None, fingers={}, steps=0, restored_contacts=None),
        components=[component],
        robot=SimpleNamespace(
            left_entity=SimpleNamespace(get_active_joints=lambda: []),
            left_gripper_val=0,
            right_gripper_val=1,
        ),
    )
    state = adapter.get_state()
    component.origin_z, component.stage_success_tag = 0.80, True
    adapter.set_state(state)
    assert component.origin_z == 0.74 and not component.stage_success_tag
