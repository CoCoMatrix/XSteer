"""Construct native predicate witnesses for check_task, in the requested event order."""

import itertools

import numpy as np


def vertices(env, name):
    model, data = env.sim.model, env.sim.data
    meshes = []
    for geom in env.get_object(name).contact_geoms:
        gid = model.geom_name2id(geom)
        mesh = model.geom_dataid[gid]
        if model.geom_type[gid] == 7 and mesh >= 0:
            start = model.mesh_vertadr[mesh]
            points = model.mesh_vert[start : start + model.mesh_vertnum[mesh]]
        else:
            points = np.array(list(itertools.product((-1, 1), repeat=3))) * model.geom_size[gid]
        meshes.append(points @ data.geom_xmat[gid].reshape(3, 3).T + data.geom_xpos[gid])
    return np.vstack(meshes)


def place(env, goal, previous):
    _, name, dest = goal
    sim = env.sim
    joint = env.get_object(name).joints[0]
    pose = sim.data.get_joint_qpos(joint).copy()
    center = env.object_states_dict[dest].get_geom_state()["pos"].copy()
    body = sim.data.body_xpos[env.obj_body_id[name]].copy()
    offset = pose[:3] - body
    site = env.object_states_dict[dest].object_state_type == "site"
    if site:
        source_z = body[2] - center[2]
        heights = np.r_[
            source_z, source_z - 0.0005, source_z - 0.0015, 0.0, np.arange(0.135, -0.18, -0.0015)
        ]
    else:
        nominal = (
            vertices(env, dest)[:, 2].max() - center[2] + body[2] - vertices(env, name)[:, 2].min()
        )
        heights = np.r_[nominal, np.linspace(max(0.08, nominal + 0.008), 0.0, 81)]
    # Try separate positions for objects sharing a receptacle.
    used = [
        sim.data.body_xpos[env.obj_body_id[g[1]]][:2].copy()
        for g in previous
        if len(g) == 3 and g[2] == dest
    ]
    slots = [
        (0.0, 0.0),
        (0.035, 0.0),
        (-0.035, 0.0),
        (0.0, 0.035),
        (0.0, -0.035),
        (0.035, 0.035),
        (-0.035, -0.035),
        (-0.035, 0.035),
        (0.035, -0.035),
        (0.012, 0.0),
        (-0.012, 0.0),
        (0.0, 0.012),
        (0.0, -0.012),
    ]
    if used:
        slots.sort(
            key=lambda d: min(np.linalg.norm(center[:2] + d - p) for p in used), reverse=True
        )
    for dx, dy in slots:
        for height in heights:
            pose[:3] = center + [dx, dy, height] + offset
            sim.data.set_joint_qpos(joint, pose)
            sim.forward()
            if env.goal_holds(goal) and all(env.goal_holds(g) for g in previous):
                return
    raise ValueError(f"No supported witness for {goal}")


def articulate(env, goal, previous):
    _, name = goal
    state = env.object_states_dict[name]
    obj = env.object_sites_dict[name] if state.object_state_type == "site" else env.get_object(name)
    joint = obj.joints[0]
    sim = env.sim
    for qpos in np.linspace(*sim.model.jnt_range[sim.model.joint_name2id(joint)], 13):
        sim.data.set_joint_qpos(joint, float(qpos))
        sim.forward()
        if env.goal_holds(goal) and all(env.goal_holds(g) for g in previous):
            return
    raise ValueError(f"No in-range joint coordinate satisfies {goal}")


def solve(env, condition):
    """Edit joint coordinates, committing one event at a time to the native task."""
    previous = []
    for goal in env.scene["conditions"][condition]["goals"]:
        if goal[0].lower() in {"on", "in"}:
            place(env, goal, previous)
        else:
            articulate(env, goal, previous)
        env._post_process()
        env.observe_goals()
        previous.append(goal)
