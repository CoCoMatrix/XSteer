"""Native simulator and task-history snapshots across resets of the same scene."""

from copy import deepcopy

MODEL_FIELDS = (
    "body_pos",
    "body_quat",
    "body_mass",
    "body_inertia",
    "geom_pos",
    "geom_quat",
    "geom_size",
    "geom_rgba",
    "geom_matid",
    "geom_friction",
    "mat_rgba",
    "cam_pos",
    "cam_quat",
    "cam_fovy",
    "light_pos",
    "light_dir",
    "light_diffuse",
    "light_specular",
    "light_ambient",
    "dof_damping",
    "dof_frictionloss",
    "jnt_stiffness",
)
ENV_FIELDS = (
    "hammer_route_history",
    "guard_collision",
    "guard_first_collision",
    "passage_order",
    "barrier_collision",
    "first_barrier_contact",
    "motion_history",
    "container_initial_poses",
    "container_history",
    "fold_initial_angles",
    "fold_left_right",
    "fold_history",
    "food_initial_positions",
    "food_history",
    "previous_pressed",
    "mouse_joint_initial",
    "initial_bottom_heights",
    "latest_shutter_pressed",
    "nail_initial_position",
    "previous_face_z",
    "velocity_history",
    "contact_history",
    "grasp_steps",
    "region_history",
    "region_axis",
    "region_sign",
    "plant_order",
    "spray_history",
    "spray_failed",
)


def capture(env, info):
    return {
        "task": env.task,
        "data": deepcopy(env.data),
        "model": {name: getattr(env.model, name).copy() for name in MODEL_FIELDS},
        "headlight": {
            name: getattr(env.model.vis.headlight, name).copy()
            for name in ("ambient", "diffuse", "specular")
        },
        "machine": deepcopy(vars(env.state_machine)),
        "env": {name: deepcopy(getattr(env, name)) for name in ENV_FIELDS if hasattr(env, name)},
        "rng": {
            name: getattr(env, name).get_state()
            for name in ("reset_rng", "visual_rng", "dynamics_rng")
        },
        "info": deepcopy(info),
    }


def restore(env, snapshot):
    if env.task != snapshot["task"]:
        raise ValueError("Snapshot belongs to a different mother task")
    if snapshot["data"].qpos.shape != env.data.qpos.shape:
        raise ValueError("Snapshot model dimensions differ")
    for name, value in snapshot["model"].items():
        getattr(env.model, name)[:] = value
    for name, value in snapshot["headlight"].items():
        getattr(env.model.vis.headlight, name)[:] = value
    for name, value in snapshot["env"].items():
        setattr(env, name, deepcopy(value))
    for name, value in snapshot["rng"].items():
        getattr(env, name).set_state(value)
    # Preserve the currently selected condition. Event history is rescored below.
    config = {
        name: deepcopy(getattr(env.state_machine, name))
        for name in ("password", "screen_effect")
        if hasattr(env.state_machine, name)
    }
    vars(env.state_machine).update(deepcopy(snapshot["machine"]))
    vars(env.state_machine).update(config)
    # mj_forward would refresh post-integration derived values that the native
    # controller has not refreshed yet, changing its next input. Copy all MjData
    # (including cached sensors and solver warm-start) for exact continuation.
    env.data = deepcopy(snapshot["data"])
    info = deepcopy(snapshot["info"])
    if hasattr(env, "rescore_history"):
        info = env.rescore_history()
    return env.observation(), info
