"""Private replay witnesses for the Codex failure-history experiment."""

import json

import numpy as np

from .execution_layout import LATENT_FIELDS

NATIVE_ACTORS = {
    "handover_block": ("box", "target_box"),
    "open_microwave": ("microwave",),
    "place_empty_cup": ("cup", "coaster"),
    "move_stapler_pad": ("stapler", "pad"),
    "stack_blocks_three": ("block1", "block2", "block3"),
}


def witness(env):
    import sapien

    robot = env.robot
    robot_body = robot.left_entity
    actors = getattr(env, "scene_objects", None)
    native = getattr(env, "success_eval_version", "") == "robotwin-native-final-v1"
    if native:
        actors = {name: getattr(env, name) for name in NATIVE_ACTORS[type(env).__name__]}
    if actors is None:
        actors = {"block": env.box, "target": env.target_box}
    poses = {}
    velocities = {}
    joints_by_actor = {}
    names = set()
    for name, actor in actors.items():
        pose = actor.get_pose()
        poses[name] = np.r_[pose.p, pose.q].tolist()
        if hasattr(actor.actor, "get_links"):
            names.update(link.name for link in actor.actor.get_links())
            joints_by_actor[name] = dict(position=actor.get_qpos(), velocity=actor.get_qvel())
            continue
        names.add(actor.actor.name)
        body = actor.actor.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
        if body is not None:
            velocities[name] = np.r_[body.linear_velocity, body.angular_velocity].tolist()
    pairs = set()
    for contact in env.scene.get_contacts():
        pair = tuple(sorted(b.entity.name for b in contact.bodies))
        if names.intersection(pair) and any(point.separation <= 0.0005 for point in contact.points):
            pairs.add(pair)
    fields = (
        "pushed",
        "lifted",
        "giver_held",
        "receiver_held",
        "in_transfer",
        "clear_ticks",
        "contacted_board",
        "touched_load",
        "completed_pull",
        "recontacted",
        "head_contact_observed",
        "push_count",
        "success_ticks",
        "rim_contact",
    )
    state = {key: getattr(env, key) for key in fields if hasattr(env, key)}
    if hasattr(env, "get_task_state"):
        state.update(env.get_task_state())
    extra = {}
    latent = LATENT_FIELDS.get(type(env).__name__)
    if latent:
        extra["latent"] = {k: getattr(env, k) for k in latent}
    if native:
        extra["latent"] = {
            k: getattr(env, k) for k in ("model_id", "stapler_id", "color_name") if hasattr(env, k)
        }
        if joints_by_actor:
            extra["articulations"] = joints_by_actor
    if native or latent or getattr(env, "success_eval_version", "").startswith("robotwin-p-"):
        extra["eef"] = {arm: getattr(robot, f"get_{arm}_tcp_pose")() for arm in ("left", "right")}
        if hasattr(env, "mechanism"):
            extra["mechanism"] = {
                "position": env.mechanism.get_qpos(),
                "velocity": env.mechanism.get_qvel(),
            }
        if hasattr(env, "fitted"):
            extra["fitted"] = bool(env.fitted)
    joints = robot_body.get_active_joints()
    return {
        **extra,
        "poses": poses,
        "velocities": velocities,
        "contacts": sorted(pairs),
        "qpos": robot_body.get_qpos().tolist(),
        "qvel": robot_body.get_qvel().tolist(),
        "drives": [[*j.get_drive_target(), *j.get_drive_velocity_target()] for j in joints],
        "grippers": [robot.left_gripper_val, robot.right_gripper_val],
        "task": state,
        "rubric": {"native_success": bool(env.check_success())} if native else env.rubric(),
    }


def encode(value):
    return json.dumps(value, default=lambda obj: np.asarray(obj).tolist(), sort_keys=True)
