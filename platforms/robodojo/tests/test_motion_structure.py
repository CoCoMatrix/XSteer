"""Single-file tasks stay CPU-importable and cannot disable their scene changes."""

import importlib
import inspect
import subprocess
import sys
import types
from unittest.mock import patch

import pytest

from platforms.robodojo.adapter import validate_task_kwargs
from platforms.robodojo.variants.instruct.motion import TASK_BUILDERS


def test_all_motion_helpers_import_without_native_simulator():
    code = (
        "import importlib,sys; "
        "[importlib.import_module('platforms.robodojo.tasks.'+t) "
        f"for t in {list(TASK_BUILDERS)!r}]; "
        "assert not any(n == 'task' or n.startswith(('task.', 'isaaclab', 'omni.')) "
        "for n in sys.modules)"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize("task", TASK_BUILDERS)
def test_native_loader_gets_subclass_with_required_scene_change(task):
    entry = TASK_BUILDERS[task]()[0]
    native_name = f"task.RoboDojo.tasks.{entry.base_task}"
    native = types.ModuleType(native_name)

    class Native:
        def __init__(self, config, app, **kwargs):
            self.native_kwargs = kwargs

    setattr(native, entry.base_task, Native)
    # Bottle class imports its quaternion helper only when the simulator loads it.
    quaternions = types.ModuleType("transforms3d.quaternions")
    quaternions.quat2mat = lambda q: None
    module = importlib.import_module(f"platforms.robodojo.tasks.{task}")
    with patch.dict(sys.modules, {native_name: native, "transforms3d.quaternions": quaternions}):
        try:
            cls = getattr(module, task)  # Same contract as RoboDojo's task_registry.
            assert issubclass(cls, Native)
            assert getattr(module, task) is cls
            assert "obstacle_enabled" not in inspect.signature(cls).parameters
            with pytest.raises(ValueError, match="Unsupported constructor kwargs"):
                validate_task_kwargs(cls, {"obstacle_enabled": False})
            kwargs = {k: v for k, v in entry.task_kwargs.items() if k != "layout_set"}
            env = cls(None, None, **kwargs)
            if hasattr(env, "obstacle_spec"):
                assert (env.obstacle_spec.dimensions > 0).all()
            elif env.raised_labels:
                assert env.pedestal_height > 0
            else:
                assert env.obstacle_height > 0 and env.obstacle_xy is not None
            with pytest.raises(ValueError, match="obstacle_enabled is unsupported"):
                cls(None, None, obstacle_enabled=False, **kwargs)
        finally:
            module.__dict__.pop(task, None)


@pytest.mark.parametrize(
    "module",
    (
        "platforms.robodojo.tools.solve_deposit_coin",
        "platforms.robodojo.tools.run_motion_candidate",
    ),
)
def test_active_motion_runner_has_no_native_or_frozen_trajectory_mode(module):
    result = subprocess.run(
        [sys.executable, "-m", module, "--help"], capture_output=True, text=True, check=True
    )
    for option in ("--mode", "--controller", "--replay-actions"):
        assert option not in result.stdout
