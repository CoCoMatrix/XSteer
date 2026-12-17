"""CPU contract for articulated-object snapshots; real reset checks are separate."""

import sys
from copy import deepcopy
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from platforms.robodojo import snapshot


class Object:
    dof_names = ["hinge"]

    def __init__(self):
        self.position = np.array([0.1, 0.2, 0.3])
        self.orientation = np.array([1.0, 0, 0, 0])
        self.linear_velocity = np.zeros(3)
        self.angular_velocity = np.zeros(3)
        self.joint_positions = np.array([0.7])
        self.joint_velocities = np.array([0.02])
        self.action = SimpleNamespace(
            joint_positions=np.array([0.8]),
            joint_velocities=None,
            joint_efforts=None,
            joint_indices=None,
        )

    def get_world_pose(self):
        return self.position, self.orientation

    def set_world_pose(self, position, orientation):
        self.position, self.orientation = np.asarray(position), np.asarray(orientation)

    def get_applied_action(self):
        return self.action

    def apply_action(self, action):
        self.action = action


for _name in ("linear_velocity", "angular_velocity", "joint_positions", "joint_velocities"):
    setattr(Object, "get_" + _name, lambda self, name=_name: getattr(self, name))
    setattr(
        Object,
        "set_" + _name,
        lambda self, value, name=_name: setattr(self, name, np.asarray(value)),
    )


@pytest.fixture
def adapter(monkeypatch):
    obj = Object()
    record = {"label": "laptop", "inst_name": "laptop_0", "category": "laptop", "category_idx": 0}
    lm = SimpleNamespace(
        object_records_by_type=["Articulation"],
        get_layout_records=lambda idx, typ: [record],
        get_scene_object=lambda idx, name: obj,
    )
    parser = SimpleNamespace(robot_origin_endpose=[{}], pre_state=[{}])
    rm = SimpleNamespace(func_parser=parser, reset=lambda: None, step=lambda: None)
    env = SimpleNamespace(
        num_envs=1,
        task_name="storage",
        scene_manager=SimpleNamespace(layout_manager=lm),
        robot_manager=SimpleNamespace(
            robot_key=[], control_manager=SimpleNamespace(prev_control=[1], reset=lambda: None)
        ),
        reward_manager=rm,
        take_action_cnt=[12],
        success=[False],
        sim=SimpleNamespace(
            scene=SimpleNamespace(write_data_to_sim=lambda: None, update=lambda dt: None),
            sim=SimpleNamespace(forward=lambda: None),
        ),
        get_task_state=lambda: {"events": {"laptop": 10}},
        set_task_state=lambda state: setattr(env, "restored_history", deepcopy(state)),
        run_reward=lambda: None,
        get_task_success=lambda: {"success": False},
    )
    monkeypatch.setattr(snapshot, "refresh_cameras_after_state_change", lambda adapter: None)
    torch = ModuleType("torch")
    torch.as_tensor = np.asarray
    monkeypatch.setitem(sys.modules, "torch", torch)
    types = ModuleType("isaacsim.core.utils.types")
    types.ArticulationAction = SimpleNamespace
    monkeypatch.setitem(sys.modules, "isaacsim.core.utils.types", types)
    return SimpleNamespace(env=env, _t=12, obj=obj)


def test_hinge_velocity_and_targets_restore_alongside_history(adapter):
    saved = snapshot.capture(adapter)
    assert saved["version"] == 2
    adapter.obj.joint_positions[:] = 0
    adapter.obj.joint_velocities[:] = 0
    adapter.obj.position[:] = 0
    snapshot.restore(adapter, saved)
    np.testing.assert_array_equal(adapter.obj.joint_positions, [0.7])
    np.testing.assert_array_equal(adapter.obj.joint_velocities, [0.02])
    np.testing.assert_array_equal(adapter.obj.action.joint_positions, [0.8])
    np.testing.assert_array_equal(adapter.obj.position, [0.1, 0.2, 0.3])
    assert adapter.env.restored_history == {"events": {"laptop": 10}}
    assert adapter.env.success == [False]  # A failed native query must not become successful.


def test_missing_joint_state_is_rejected_before_mutation(adapter):
    saved = snapshot.capture(adapter)
    del saved["articulations"]["laptop"]
    with pytest.raises(ValueError, match="coverage"):
        snapshot.restore(adapter, saved)
    np.testing.assert_array_equal(adapter.obj.joint_positions, [0.7])


def test_dof_identity_mismatch_is_rejected(adapter):
    saved = snapshot.capture(adapter)
    saved["articulations"]["laptop"]["dof_names"] = ["different_hinge"]
    with pytest.raises(ValueError, match="joint identities"):
        snapshot.restore(adapter, saved)


def test_rigid_only_snapshot_keeps_version_one(adapter):
    adapter.env.scene_manager.layout_manager.object_records_by_type = ["Rigid"]
    saved = snapshot.capture(adapter)
    assert saved["version"] == 1 and saved["articulations"] == {}
    adapter.obj.position[:] = 0
    snapshot.restore(adapter, saved)
    np.testing.assert_array_equal(adapter.obj.position, [0.1, 0.2, 0.3])
