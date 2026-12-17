"""CPU contract tests and real USD authoring tests; no physical success is inferred."""

import importlib
import sys
import types
from unittest.mock import patch

import numpy as np
import pytest

from platforms.robodojo.adapter import validate_task_kwargs
from platforms.robodojo.tasks import SOLVERS, TASKS, register
from platforms.robodojo.tasks.deposit_coin_motion import (
    OBSTACLE_NAME,
    ObstacleSpec,
    author_obstacle,
    check_initial_objects,
    segment_intersects_box,
)
from platforms.robodojo.variants.instruct.motion import make_entry
from xsteer.suite_builder import build_suite


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf"), True, "0.1"])
def test_invalid_dimensions_rejected(value):
    with pytest.raises(ValueError):
        make_entry(height=value)


@pytest.mark.parametrize("kwargs", [{"obstacle_x": 0.2}, {"side": "left"}])
def test_unsupported_scene_changes_rejected(coin_task_module, kwargs):
    with pytest.raises(ValueError, match="Unsupported constructor kwargs"):
        validate_task_kwargs(coin_task_module.deposit_coin_motion, kwargs)


def test_explicit_obstacle_dimensions_are_forwardable(coin_task_module):
    cls = coin_task_module.deposit_coin_motion
    validate_task_kwargs(
        cls, {"obstacle_length": 0.02, "obstacle_width": 0.06, "obstacle_height": 0.3}
    )
    env = cls(None, None, obstacle_height=0.2)
    assert env.obstacle_spec.height == 0.2
    with pytest.raises(ValueError):
        cls(None, None, obstacle_height=-0.1)


def test_nonvalidated_seed_does_not_silently_change_layout(coin_task_module):
    from platforms.robodojo.tasks._seed_layouts import seed_layouts

    pinned = seed_layouts("deposit_coin_motion")
    unpinned = next(s for s in range(1, 100) if s not in pinned)
    env = coin_task_module.deposit_coin_motion(None, None)
    # Without the pinned seed map (configure_evaluation not run) no seed may load.
    with pytest.raises(ValueError, match="no pinned layout"):
        env.reset(seed=[0])
    env.seed_manager = types.SimpleNamespace(seed_info={s: str(p) for s, p in pinned.items()})
    # A seed outside the pinned map never falls back to an installed upstream layout.
    with pytest.raises(ValueError, match="no pinned layout"):
        env.reset(seed=[unpinned])


def test_suite_builds_without_loading_isaac():
    suite = build_suite("robodojo", "dev")
    entry = next(e for e in suite.entries if e.task == "deposit_coin_motion")
    assert entry.base_task == "deposit_coin"
    assert entry.success_predicate is None
    assert entry.counterfactual_group is None
    assert "avoiding the obstacle" in entry.instruction


def test_box_segment_parallel_and_point_cases():
    lo, hi = ObstacleSpec(height=0.18).bounds(0.765)
    assert segment_intersects_box([-0.3, -0.15, 0.82], [0.3, -0.15, 0.86], lo, hi)
    assert not segment_intersects_box([-0.3, -0.15, 1], [0.3, -0.15, 1], lo, hi)
    assert segment_intersects_box(lo, lo, lo, hi)
    assert not segment_intersects_box(hi + 1, hi + 1, lo, hi)


def test_obstacle_must_fit_on_table():
    with pytest.raises(ValueError, match="table"):
        ObstacleSpec(length=5).check_table(
            {"height": 0.765, "pos": [0, -0.05, 0.74], "size": [-0.7, -0.55, 0.7, 0.55]}
        )


def test_initial_overlap_rejected_instead_of_moving_native_objects():
    pytest.importorskip("pxr")
    record = {"label": "coin0", "default_pos": [0, -0.15, 0.8], "default_ori": [1, 0, 0, 0]}
    metadata = {"geometry": {"aligned_bbox": {"vertices": [[-0.01] * 3, [0.01] * 3]}}}
    with pytest.raises(ValueError, match="overlaps initial coin0"):
        check_initial_objects(ObstacleSpec(), 0.765, [(record, metadata)])
    assert record["default_pos"] == [0, -0.15, 0.8]
    record["default_pos"] = [-0.3, -0.15, 0.8]
    check_initial_objects(ObstacleSpec(), 0.765, [(record, metadata)])


def test_real_usd_obstacle_fixed_static_and_reset_idempotent(tmp_path):
    pytest.importorskip("pxr")
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.CreateNew(str(tmp_path / "scene.usda"))
    # Also check the environment transform is applied exactly once.
    root = UsdGeom.Xform.Define(stage, "/World/envs/env_1")
    root.AddTranslateOp().Set(Gf.Vec3d(3, 0, 0))
    for height in (0.12, 0.2, 0.12):
        spec = ObstacleSpec(height=height)
        for _ in range(2):
            prim = author_obstacle(stage, str(root.GetPath()), spec, 0.765)
        assert prim.HasAPI(UsdPhysics.CollisionAPI)
        assert not prim.HasAPI(UsdPhysics.RigidBodyAPI)
        assert UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
        box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
        world = box.ComputeWorldBound(prim).ComputeAlignedRange()
        lo, hi = spec.bounds(0.765)
        assert np.allclose(world.GetMin(), lo + [3, 0, 0])
        assert np.allclose(world.GetMax(), hi + [3, 0, 0])
        assert len(UsdGeom.Xformable(prim).GetOrderedXformOps()) == 2
        assert len([p for p in stage.Traverse() if p.GetName() == OBSTACLE_NAME]) == 1
    stage.GetRootLayer().Save()
    reopened = Usd.Stage.Open(str(tmp_path / "scene.usda"))
    assert reopened.GetPrimAtPath(prim.GetPath()).HasAPI(UsdPhysics.CollisionAPI)


@pytest.fixture
def coin_task_module():
    class Native:
        def __init__(self, config, app, **kwargs):
            pass

        def run_reward(self):
            return "native reward"

        def get_score(self):
            return "native score"

    native_module = types.ModuleType("task.RoboDojo.tasks.deposit_coin")
    native_module.deposit_coin = Native
    package = types.ModuleType("task.RoboDojo.tasks")
    package.__path__ = []
    name = "task.RoboDojo.tasks.deposit_coin_motion"
    with patch.dict(
        sys.modules,
        {
            "task": types.ModuleType("task"),
            "task.RoboDojo": types.ModuleType("task.RoboDojo"),
            "task.RoboDojo.tasks": package,
            "task.RoboDojo.tasks.deposit_coin": native_module,
        },
    ):
        register("deposit_coin_motion")
        sys.modules.pop(name, None)
        try:
            module = importlib.import_module(name)
            module.native_standin = Native
            yield module
        finally:
            sys.modules.pop(name, None)


def test_shared_loader_preserves_native_reward_and_score(coin_task_module):
    cls = coin_task_module.deposit_coin_motion
    assert cls.run_reward is coin_task_module.native_standin.run_reward
    assert cls.get_score is coin_task_module.native_standin.get_score
    assert TASKS["deposit_coin_motion"] == "deposit_coin"
    assert "classify_objects_semantic" in TASKS
    assert "classify_objects_semantic" in SOLVERS


def test_registered_solver_delegates_without_changing_actions(coin_task_module):
    adapter, entry = object(), make_entry()
    with patch.object(coin_task_module, "solve", return_value={"handover_verified": True}) as solve:
        assert SOLVERS["deposit_coin_motion"](adapter, entry) == {"handover_verified": True}
        solve.assert_called_once_with(adapter, entry)


def test_solver_requires_physical_handover(coin_task_module):
    BimanualCoinExpert = coin_task_module.DepositCoinMotionExpert

    adapter = types.SimpleNamespace(check_success=lambda entry: {"success": True})
    with (
        patch.object(BimanualCoinExpert, "__init__", return_value=None),
        patch.object(BimanualCoinExpert, "solve", return_value={"handover_verified": False}),
        pytest.raises(RuntimeError, match="did not complete"),
    ):
        coin_task_module.solve(adapter, make_entry())


def test_native_reward_latch_is_not_replaced_by_live_rubric(coin_task_module):
    env = coin_task_module.deposit_coin_motion(None, None)
    env.reward_manager = types.SimpleNamespace(
        get_reward=lambda: [1.0], check_list=[[["live-check"]]], check_once=lambda check, idx: False
    )
    transformer = types.ModuleType("utils.transformer")
    transformer.safe_deepcopy_keep_callable = lambda value: value
    with patch.dict(sys.modules, {"utils.transformer": transformer}):
        result = env.get_task_success()
    assert result == {"success": True, "rubric": {"check:0:0": False}}


def test_settings_comparison_ignores_only_declared_identity_and_obstacle():
    from copy import deepcopy

    from platforms.robodojo.tools.compare_deposit_coin_paths import (
        only_obstacle_and_task_identity_differ,
    )

    native = {
        "native_task_name": "deposit_coin",
        "physics_dt": 0.004,
        "configs": {"eval_cfg": {"task_name": "deposit_coin"}},
        "object_pose": {"coin0": [-0.3, 0.0, 0.8]},
    }
    motion = deepcopy(native)
    motion["native_task_name"] = "deposit_coin_motion"
    motion["configs"]["eval_cfg"]["task_name"] = "deposit_coin_motion"
    motion["added_obstacle"] = {"static_collider": True}
    assert only_obstacle_and_task_identity_differ(native, motion)
    for section, value in (("physics_dt", 0.005), ("object_pose", {"coin0": [0.3, 0.0, 0.8]})):
        changed = deepcopy(motion)
        changed[section] = value
        assert not only_obstacle_and_task_identity_differ(native, changed)
    motion["added_obstacle"]["static_collider"] = False
    assert not only_obstacle_and_task_identity_differ(native, motion)
