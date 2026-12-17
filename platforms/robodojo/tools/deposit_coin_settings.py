"""Read-only evidence of the native settings and reset state used by a coin trial."""

from __future__ import annotations

import json

import numpy as np


def plain(value):
    from omegaconf import OmegaConf

    if OmegaConf.is_config(value):
        return plain(OmegaConf.to_container(value, resolve=True))
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy().tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if hasattr(value, "to_dict"):
        return plain(value.to_dict())
    if callable(value):
        return f"{value.__module__}.{value.__qualname__}"
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"Unsupported settings value: {type(value)}")


def save_settings(adapter, output):
    env = adapter.env
    state = adapter.privileged_state()
    rm = env.robot_manager
    snapshot = {
        "native_task_name": env.task_name,
        "step_limit": env.step_lim,
        "physics_dt": env.dt,
        "configs": {
            key: plain(getattr(env, key))
            for key in ("sim_config", "scene_config", "robot_config", "camera_config", "eval_cfg")
        },
        "resolved_simulation_config": plain(env.sim_cfg),
        "generated_scene": plain(env.scene_manager.config),
        "table": plain(env.scene_manager.layout_manager.table_info),
        "object_pose": plain(state.object_pose),
        "ee_pose": plain(state.ee_pose),
        "joint_positions_and_grippers": plain(adapter.noop_action()),
        "cameras": {name: model.model_dump(mode="json") for name, model in state.cameras.items()},
        "robots": [
            {"config": plain(entity.cfg), "root_pose": plain(entity.data.root_pose_w)}
            for robot, entity in zip(rm.robot_list, rm.robot_key, strict=True)
            if robot.robot_type == "arm"
        ],
    }
    if hasattr(env, "obstacle_spec"):
        from pxr import Usd, UsdGeom, UsdPhysics

        from platforms.robodojo.tasks.deposit_coin_motion import OBSTACLE_NAME

        sm = env.scene_manager
        prim = sm.stage.GetPrimAtPath(f"{sm.env_roots[0]}/{OBSTACLE_NAME}")
        box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
        bounds = box.ComputeWorldBound(prim).ComputeAlignedRange()
        snapshot["added_obstacle"] = {
            "bounds_world_m": [list(bounds.GetMin()), list(bounds.GetMax())],
            "static_collider": bool(
                prim.HasAPI(UsdPhysics.CollisionAPI)
                and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
                and not prim.HasAPI(UsdPhysics.RigidBodyAPI)
            ),
        }
    (output / "native_settings.json").write_text(json.dumps(snapshot, indent=2) + "\n")
