"""Physical + task snapshots for single-env rigid/articulated custom tasks.

No PhysX contact-cache serialization: this is not bit-exact trajectory replay.
Unsupported object/task state fails explicitly; capabilities.replayable stays false.
"""

from copy import deepcopy

import numpy as np


def refresh_cameras_after_state_change(adapter):
    """Recreate tiled render histories after discontinuous state writes.

    Rendering alone left stale object images in the pinned Isaac runtime.
    This changes no physics state and performs no image postprocessing.
    Ordinary adapter.step calls do not recreate render products.
    """
    env = adapter.env
    env.capture_manager.reset()
    for _ in range(8):
        env.render()
    adapter._observe()


def _objects(env):
    lm = env.scene_manager.layout_manager
    result = {}
    for typ in lm.object_records_by_type:
        records = lm.get_layout_records(0, typ)
        if records and typ not in {"Rigid", "Geometry", "Articulation", "Fluid"}:
            raise NotImplementedError(f"Snapshots do not support {typ}")
        for record in records:
            label = record.get("label")
            if label is None:
                raise NotImplementedError("Snapshots require labeled scene objects")
            result[label] = (typ, record, lm.get_scene_object(0, record["inst_name"]))
    return result


def _particles(fluid):
    """Particle positions and velocities of a RoboDojo FluidObject (USD point instancer)."""
    pi = fluid.point_instancer
    return {
        "positions": np.array(pi.GetPositionsAttr().Get(), dtype=np.float32),
        "velocities": np.array(pi.GetVelocitiesAttr().Get(), dtype=np.float32),
    }


def _set_particles(fluid, value):
    from pxr import Vt

    pi = fluid.point_instancer
    if len(pi.GetPositionsAttr().Get()) != len(value["positions"]):
        raise ValueError("Snapshot particle count differs")
    pi.GetPositionsAttr().Set(Vt.Vec3fArray.FromNumpy(value["positions"]))
    pi.GetVelocitiesAttr().Set(Vt.Vec3fArray.FromNumpy(value["velocities"]))


def _signature(objects):
    return {
        label: (typ, r["category"], int(r["category_idx"]))
        for label, (typ, r, _) in objects.items()
    }


# Isaac reads back written poses with float32 noise (observed up to 1e-6), so a restored
# snapshot never matches bit for bit. Snapshots keep object state on a 1e-5 grid: restore
# writes grid values, and their read-back rounds to the same grid point.
GRID_DECIMALS = 5


def _grid(value):
    return np.round(value, GRID_DECIMALS)


# Values restore() wrote, reported back by capture() until physics advances: Isaac reads
# a written pose back with float32 noise, sometimes past a grid boundary. The adapter
# clears this on reset and on every step.
RESTORED_ATOL = 1e-4


def _as_written(adapter, kind, label, values):
    written = getattr(adapter, "_restored", {}).get((kind, label))
    if written is None or set(written) != set(values):
        return values
    if all(
        np.shape(values[k]) == np.shape(written[k])
        and np.allclose(values[k], written[k], atol=RESTORED_ATOL, rtol=0)
        for k in values
    ):
        return deepcopy(written)
    return values


def capture(adapter):
    from .adapter import as_numpy

    env = adapter.env
    if env.num_envs != 1 or not hasattr(env, "get_task_state"):
        raise NotImplementedError("This task has no explicit snapshot contract")
    objects = _objects(env)
    rigid, geometry, articulations, fluids = {}, {}, {}, {}
    for label, (typ, _, obj) in objects.items():
        if typ == "Fluid":
            fluids[label] = _particles(obj)
        elif typ in {"Rigid", "Articulation"}:
            p, q = obj.get_world_pose()
            rigid[label] = _as_written(
                adapter,
                "rigid",
                label,
                {
                    "position": _grid(as_numpy(p)),
                    "orientation": _grid(as_numpy(q)),
                    "linear_velocity": _grid(as_numpy(obj.get_linear_velocity())),
                    "angular_velocity": _grid(as_numpy(obj.get_angular_velocity())),
                },
            )
            if typ == "Articulation":
                action = obj.get_applied_action()
                articulations[label] = {
                    "dof_names": list(obj.dof_names),
                    **_as_written(
                        adapter,
                        "joints",
                        label,
                        {
                            "joint_positions": _grid(as_numpy(obj.get_joint_positions())),
                            "joint_velocities": _grid(as_numpy(obj.get_joint_velocities())),
                        },
                    ),
                    "applied_action": {
                        name: None
                        if getattr(action, name) is None
                        else as_numpy(getattr(action, name))
                        for name in (
                            "joint_positions",
                            "joint_velocities",
                            "joint_efforts",
                            "joint_indices",
                        )
                    }
                    if action is not None
                    else None,
                }
        else:
            geometry[label] = as_numpy(obj.get_state(is_relative=False)["root_pose"])
    robots = []
    for key in env.robot_manager.robot_key:
        robots.append(
            {
                "root_state": as_numpy(key.data.root_state_w),
                "joint_pos": as_numpy(key.data.joint_pos),
                "joint_vel": as_numpy(key.data.joint_vel),
                "position_target": as_numpy(key.data.joint_pos_target),
                "velocity_target": as_numpy(key.data.joint_vel_target),
                "effort_target": as_numpy(key.data.joint_effort_target),
            }
        )
    return deepcopy(
        {
            "version": 2 if articulations else 1,
            "task": env.task_name,
            "signature": _signature(objects),
            "rigid": rigid,
            "geometry": geometry,
            "articulations": articulations,
            "fluids": fluids,
            "robots": robots,
            "previous_control": env.robot_manager.control_manager.prev_control,
            "task_state": env.get_task_state(),
            "t": adapter._t,
            "action_count": env.take_action_cnt,
            "native_env_success": env.success,
        }
    )


def restore(adapter, state):
    import torch

    from .adapter import as_numpy

    env = adapter.env
    if state["version"] not in (1, 2) or state["task"] != env.task_name:
        raise ValueError("Incompatible task snapshot")
    objects = _objects(env)
    if state["signature"] != _signature(objects):
        raise ValueError("Snapshot object identities do not match this reset")
    if len(state["robots"]) != len(env.robot_manager.robot_key):
        raise ValueError("Snapshot robot count mismatch")
    expected_articulations = {
        label for label, (typ, _, _) in objects.items() if typ == "Articulation"
    }
    if set(state.get("articulations", {})) != expected_articulations:
        raise ValueError("Snapshot articulation coverage mismatch")
    for label, value in state.get("articulations", {}).items():
        if list(objects[label][2].dof_names) != value["dof_names"]:
            raise ValueError("Snapshot articulation joint identities differ")
    for label, pose in state["geometry"].items():
        current = as_numpy(objects[label][2].get_state(is_relative=False)["root_pose"])
        if not np.allclose(current, pose, atol=1e-7, rtol=0):
            raise ValueError("Static geometry changed between entries")
    initial_robot_poses = deepcopy(env.reward_manager.func_parser.robot_origin_endpose)
    initial_object_states = deepcopy(env.reward_manager.func_parser.pre_state)
    env._sampling = False
    for label, value in state["rigid"].items():
        obj = objects[label][2]
        obj.set_world_pose(position=value["position"], orientation=value["orientation"])
        obj.set_linear_velocity(torch.as_tensor(value["linear_velocity"]))
        obj.set_angular_velocity(torch.as_tensor(value["angular_velocity"]))
    expected_fluids = {label for label, (typ, _, _) in objects.items() if typ == "Fluid"}
    if set(state.get("fluids", {})) != expected_fluids:
        raise ValueError("Snapshot fluid coverage mismatch")
    for label, value in state.get("fluids", {}).items():
        _set_particles(objects[label][2], value)
    for label, value in state.get("articulations", {}).items():
        from isaacsim.core.utils.types import ArticulationAction

        obj = objects[label][2]
        obj.set_joint_positions(torch.as_tensor(value["joint_positions"]))
        obj.set_joint_velocities(torch.as_tensor(value["joint_velocities"]))
        if value["applied_action"] is not None:
            obj.apply_action(ArticulationAction(**value["applied_action"]))
    for key, value in zip(env.robot_manager.robot_key, state["robots"], strict=True):

        def tensor(name, value=value, key=key):
            return torch.as_tensor(value[name], dtype=key.data.joint_pos.dtype, device=key.device)

        key.write_root_state_to_sim(tensor("root_state"))
        key.write_joint_state_to_sim(tensor("joint_pos"), tensor("joint_vel"))
        key.set_joint_position_target(tensor("position_target"))
        key.set_joint_velocity_target(tensor("velocity_target"))
        key.set_joint_effort_target(tensor("effort_target"))
    env.robot_manager.control_manager.reset()
    env.robot_manager.control_manager.prev_control = deepcopy(state["previous_control"])
    env.sim.scene.write_data_to_sim()
    env.sim.sim.forward()
    env.sim.scene.update(0.0)
    adapter._restored = {
        **{("rigid", k): deepcopy(v) for k, v in state["rigid"].items()},
        **{
            ("joints", k): {
                "joint_positions": deepcopy(v["joint_positions"]),
                "joint_velocities": deepcopy(v["joint_velocities"]),
            }
            for k, v in state.get("articulations", {}).items()
        },
    }
    env.reward_manager.reset()
    env.reward_manager.func_parser.robot_origin_endpose = initial_robot_poses
    env.reward_manager.func_parser.pre_state = initial_object_states
    env.run_reward()
    env.set_task_state(deepcopy(state["task_state"]))
    env.success = deepcopy(state.get("native_env_success", [True]))
    env.reward_manager.step()
    adapter._t = int(state["t"])
    env.take_action_cnt = deepcopy(state["action_count"])
    env.end_flag = [bool(env.get_task_success()["success"])]
    refresh_cameras_after_state_change(adapter)
