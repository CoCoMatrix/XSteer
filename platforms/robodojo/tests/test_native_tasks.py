"""Task-independent contracts without starting Isaac Sim."""

from types import SimpleNamespace

import numpy as np
import pytest

from platforms.robodojo.adapter import (
    RoboDojoAdapter,
    native_object_poses,
    validate_task_kwargs,
)
from xsteer.schema.suite import SuiteEntry


def entry(task="stack_blocks", **kwargs):
    return SuiteEntry(
        entry_id="native-test",
        platform="robodojo",
        track="instruct",
        split="standard",
        base_task=task,
        task=task,
        seeds=[0],
        reference_plan=[{"subtask": "native task", "target_ids": [], "predicate": "native_test"}],
        task_kwargs=kwargs,
    )


def test_task_constructor_parameters_inherited_and_unknown_rejected():
    class Common:
        def __init__(self, config, app, *, side="left", **kwargs):
            pass

    class Task(Common):
        pass

    validate_task_kwargs(Task, {"side": "right"})
    with pytest.raises(ValueError, match="sied"):
        validate_task_kwargs(Task, {"sied": "right"})
    with pytest.raises(ValueError, match="app"):
        validate_task_kwargs(Task, {"app": "override"})


@pytest.mark.parametrize("value", [-1, 1.5, "0", True])
def test_layout_index_is_not_silently_coerced(value):
    with pytest.raises(ValueError, match="layout_set"):
        RoboDojoAdapter().reset(entry(layout_set=value), 0)
    with pytest.raises(ValueError, match="seed"):
        RoboDojoAdapter().reset(entry(), value)


def test_task_name_is_a_native_module_name():
    with pytest.raises(ValueError, match="module/class"):
        RoboDojoAdapter().reset(entry("../stack_blocks"), 0)


class Layout:
    def __init__(self, records):
        self.object_records_by_type = records
        self.calls = []

    def get_layout_records(self, env_idx, object_type):
        assert env_idx == 0
        return self.object_records_by_type[object_type]

    def get_instance_pose(self, *, env_idx, inst_name, relative):
        self.calls.append((inst_name, relative))
        assert not relative  # Detect the native API's default environment-relative pose.
        return np.array([4.0, 5, 6]), np.array([1.0, 0, 0, 0])


def test_object_labels_come_from_native_records_and_use_world_pose():
    lm = Layout(
        {
            "Rigid": [{"label": "new_target", "inst_name": "native_17"}],
            "Articulation": [{"label": "drawer", "inst_name": "native_21"}],
            "Geometry": [{"inst_name": "unlabeled_fixture"}],
        }
    )
    poses, types = native_object_poses(lm)
    assert set(poses) == {"new_target", "drawer"}
    assert types == {"new_target": "Rigid", "drawer": "Articulation"}
    assert lm.calls == [("native_17", False), ("native_21", False)]
    np.testing.assert_array_equal(poses["drawer"], [4, 5, 6, 1, 0, 0, 0])


def test_duplicate_labels_and_unsupported_pose_types_fail_explicitly():
    lm = Layout({"Rigid": [{"label": "a", "inst_name": "1"}, {"label": "a", "inst_name": "2"}]})
    with pytest.raises(ValueError, match="unique"):
        native_object_poses(lm)
    # A particle set has no root pose; it is skipped, not reported as an object.
    assert native_object_poses(Layout({"Fluid": [{"label": "water", "inst_name": "3"}]})) == (
        {},
        {},
    )
    with pytest.raises(NotImplementedError, match="Cloth.*shirt"):
        native_object_poses(Layout({"Cloth": [{"label": "shirt", "inst_name": "4"}]}))


def test_reward_rubric_delegates_nested_checks_without_key_collisions(monkeypatch):
    import sys

    # The production copy helper preserves bound native functions. These fixtures
    # contain only plain data, so deepcopy has equivalent semantics here.
    from copy import deepcopy

    monkeypatch.setitem(
        sys.modules, "utils.transformer", SimpleNamespace(safe_deepcopy_keep_callable=deepcopy)
    )
    native_calls = []
    nested = [("left", {}), [("right", {}), ("upright", {})]]

    def check_once(check, env_idx):
        native_calls.append((check, env_idx))
        check[0][1]["env_idx"] = env_idx
        return True

    adapter = RoboDojoAdapter()
    active = entry()
    adapter._entry = active
    adapter._native_checks = [[nested], [nested]]
    adapter.env = SimpleNamespace(
        reward_manager=SimpleNamespace(
            get_reward=lambda: [0.0],
            check_once=check_once,
        )
    )
    result = adapter.check_success(active)
    assert result == {"success": False, "rubric": {"check:0:0": True, "check:1:0": True}}
    assert len(native_calls) == 2
    assert nested[0][1] == {}  # Native parser mutations cannot corrupt later rubric calls.


def test_capabilities_are_not_shared_between_instances():
    a, b = RoboDojoAdapter(), RoboDojoAdapter()
    a.capabilities.cameras = ["custom_camera"]
    assert "cam_head" in b.capabilities.cameras


def test_custom_success_hook_is_task_independent_and_returns_owned_data():
    adapter = RoboDojoAdapter()
    active = entry("another_custom_task")
    expected = {"success": True, "rubric": {"condition": {"met": True}}}
    adapter._entry = active
    adapter.env = SimpleNamespace(get_task_success=lambda: expected)
    result = adapter.check_success(active)
    assert result == expected
    result["rubric"]["condition"]["met"] = False
    assert expected["rubric"]["condition"]["met"] is True


@pytest.fixture
def native_runtime(monkeypatch):
    import sys
    from copy import deepcopy
    from types import ModuleType

    from platforms.robodojo import adapter as module

    created = []

    class NativeTask:
        def __init__(self, config, app, *, side="left", **kwargs):
            pass

    class NativeEnv:
        num_envs = 1

        def __init__(self, task, layout_set, kwargs):
            self.task_name, self.eval_seed, self.kwargs = task, layout_set, kwargs
            self.closed, self.resets = False, []
            self.fail_reset = False
            self.reward_manager = SimpleNamespace(
                check_list=[[[("native", {})]]],
                step=lambda: None,
            )
            camera = "cam_head" if task == "stack_bowls" else "front"
            self.camera_manager = SimpleNamespace(camera_names=[[camera]])
            self.scene_manager = SimpleNamespace(layout_manager=Layout({}))
            self.sim = SimpleNamespace(sim=SimpleNamespace())
            self.obs_manager = SimpleNamespace(
                render_for_capture=lambda: None,
                get_obs=lambda **kw: [
                    {
                        "vision": {camera: {"color": np.zeros((2, 3, 3), dtype=np.uint8)}},
                        "state": {},
                        "instruction": task,
                        "additional_info": "",
                    }
                ],
            )

        def reset(self, *, seed):
            if self.fail_reset:
                raise RuntimeError("native reset failed")
            self.resets.append(seed)

        def run_reward(self):
            pass

        def close(self):
            assert self.sim.sim._disable_app_control_on_stop_handle
            self.closed = True

    def factory(cfg, app, *, model_client, **kwargs):
        env = NativeEnv(*cfg, kwargs)
        created.append(env)
        return env

    stubs = {
        "src.eval_client.eval_env": {"create_eval_env": factory},
        "task.RoboDojo.task_registry": {"load_task_class": lambda name: (name, NativeTask)},
        "utils.transformer": {"safe_deepcopy_keep_callable": deepcopy},
    }
    for name, attrs in stubs.items():
        stub = ModuleType(name)
        vars(stub).update(attrs)
        monkeypatch.setitem(sys.modules, name, stub)
    monkeypatch.setattr(module, "build_config", lambda task, layout: (task, layout))
    monkeypatch.setattr(module, "warmup_render_assets", lambda env: {})
    return created


def test_reset_reuses_environment_but_rebuilds_for_task_layout_and_kwargs(native_runtime):
    adapter = RoboDojoAdapter(app=object())
    a = entry("stack_bowls")
    adapter.reset(a, 0)
    first = adapter.env
    adapter.reset(a, 1)
    assert adapter.env is first
    assert first.resets == [[0], [1]]
    adapter.reset(entry("stack_blocks", side="right"), 0)
    assert first.closed
    assert adapter.env.kwargs == {"side": "right"}
    assert adapter.capabilities.cameras == ["front"]
    assert adapter.frame().shape == (2, 3, 3)
    adapter.reset(entry("stack_blocks", side="right", layout_set=1), 0)
    adapter.reset(entry("stack_blocks", side="left", layout_set=1), 0)
    assert len(native_runtime) == 4
    assert all(env.closed for env in native_runtime[:-1])
    assert adapter.env.eval_seed == 1
    adapter.close()
    assert all(env.closed for env in native_runtime)


def test_failed_reset_invalidates_previous_observation_and_unknown_kwargs_fail(native_runtime):
    adapter = RoboDojoAdapter(app=object())
    active = entry()
    adapter.reset(active, 0)
    adapter.env.fail_reset = True
    with pytest.raises(RuntimeError, match="native reset failed"):
        adapter.reset(active, 1)
    with pytest.raises(RuntimeError, match="reset"):
        adapter.frame()
    with pytest.raises(ValueError, match="sied"):
        adapter.reset(entry(sied="right"), 0)
    assert len(native_runtime) == 1
    adapter.close()


def test_task_can_require_full_environment_rebuild(native_runtime):
    adapter = RoboDojoAdapter(app=object())
    active = entry()
    adapter.reset(active, 0)
    first = adapter.env
    first.rebuild_on_reset = True
    adapter.reset(active, 0)
    assert first.closed
    assert adapter.env is not first
    assert len(native_runtime) == 2
    adapter.close()


def test_external_task_discovery_is_scoped_and_idempotent(monkeypatch):
    import sys
    from types import ModuleType

    from platforms.robodojo.tasks import register

    package = ModuleType("task.RoboDojo.tasks")
    package.__path__ = ["/upstream/tasks"]
    monkeypatch.setitem(sys.modules, "task.RoboDojo.tasks", package)
    register("stack_bowls")
    assert package.__path__ == ["/upstream/tasks"]
    register("classify_objects_semantic")
    register("classify_objects_semantic")
    assert len(package.__path__) == 2
    assert package.__path__[1].endswith("platforms/robodojo/tasks")
