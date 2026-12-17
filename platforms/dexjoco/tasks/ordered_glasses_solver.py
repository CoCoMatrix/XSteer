"""Physical ordered folding controllers with measured-pose placement.

The reference is recorded after OrderedGlasses' native initialization. Folding
tracks the initial glasses pose; placement transitions to the actual case pose.
Both controllers act through robot commands; no object states are assigned.
"""

from pathlib import Path

import numpy as np


def solve_first_order(adapter, reference: str | Path):
    """Execute condition A without changing simulator state or its time limit."""
    from scipy.spatial.transform import Rotation

    env = adapter.env
    if env.condition != "A":
        raise ValueError("The first-order controller only supports condition A")
    with np.load(reference, allow_pickle=False) as source:
        actions = source["actions"].copy()
        origin = source["glass_position"].copy()
        orientation = Rotation.from_matrix(source["glass_rotation"])
        case_origin = source["case_position"].copy()
        case_orientation = Rotation.from_matrix(source["case_rotation"])
        ready_step = int(source["both_folded_step"])
    if actions.ndim != 2 or actions.shape[1] != env.action_space.shape[0] or (not len(actions)):
        raise ValueError("Reference actions must match the native action space")
    if not 0 <= ready_step < len(actions) or not np.isfinite(actions).all():
        raise ValueError("Invalid reference folding boundary or actions")
    target = env.data.xpos[env.glass_body_id].copy()
    delta = Rotation.from_matrix(env.data.xmat[env.glass_body_id].reshape(3, 3)) * orientation.inv()
    case_target = env.data.xpos[env.box_body_id].copy()
    case_delta = (
        Rotation.from_matrix(env.data.xmat[env.box_body_id].reshape(3, 3)) * case_orientation.inv()
    )
    transition = None
    index = 0
    while True:
        source_action = actions[min(index, len(actions) - 1)]
        command = source_action.copy()
        if (
            transition is None
            and index >= ready_step
            and env.fold_sequence.first_completed
            and np.all(env.angles() > 1.1)
        ):
            transition = index
        weight = 0 if transition is None else min(1, (index - transition) / 40)
        command[:3] = (1 - weight) * (target + delta.apply(source_action[:3] - origin)) + weight * (
            case_target + case_delta.apply(source_action[:3] - case_origin)
        )
        rotation = Rotation.from_rotvec(weight * (case_delta * delta.inv()).as_rotvec()) * delta
        command[3:7] = (rotation * Rotation.from_quat(source_action[3:7][[1, 2, 3, 0]])).as_quat()[
            [3, 0, 1, 2]
        ]
        command[7:] = np.clip(command[7:], env.action_space.low[7:], env.action_space.high[7:])
        observation = adapter.step(command)
        if observation["terminated"] or observation["truncated"]:
            return
        index += 1


def solve_second_order(adapter, reference: str | Path):
    """Reverse folding order, with contact feedback during transport and release."""
    import mujoco
    from scipy.spatial.transform import Rotation

    from platforms.dexjoco.geometry import visual_center

    env = adapter.env
    if env.condition != "B":
        raise ValueError("The reverse-order controller only supports condition B")
    with np.load(reference, allow_pickle=False) as archive:
        ref = {key: archive[key].copy() for key in archive.files}
    prefix = ref["actions"]
    if (
        prefix.ndim != 2
        or prefix.shape != (781, env.action_space.shape[0])
        or (not np.isfinite(prefix).all())
    ):
        raise ValueError("Expected the 781-action reverse folding reference")
    body = env.glass_body_id
    source_glass = ref["glass_position"]
    source_rotation = Rotation.from_matrix(ref["glass_rotation"])
    source_case_rotation = Rotation.from_matrix(ref["case_rotation"])

    def step(command):
        observation = adapter.step(command)
        return observation["terminated"] or observation["truncated"]

    def centre():
        return visual_center(env.model, env.data.geom_xpos, env.data.geom_xmat, body)

    origin = env.data.xpos[body].copy()
    delta = Rotation.from_matrix(env.data.xmat[body].reshape(3, 3)) * source_rotation.inv()
    for index, original in enumerate(prefix):
        command = original.copy()
        command[:3] = origin + delta.apply(command[:3] - source_glass)
        command[3:7] = (delta * Rotation.from_quat(command[3:7][[1, 2, 3, 0]])).as_quat()[
            [3, 0, 1, 2]
        ]
        command[12] += 0.1 * np.clip((index - 350) / 80, 0, 1) * np.clip((664 - index) / 30, 0, 1)
        command[7:] = np.clip(command[7:], env.action_space.low[7:], env.action_space.high[7:])
        if step(command):
            return
    target_rot = Rotation.from_quat(ref["target_quaternion_xyzw"])
    target_rot = (
        Rotation.from_matrix(env.data.xmat[env.box_body_id].reshape(3, 3))
        * source_case_rotation.inv()
        * target_rot
        * Rotation.from_euler("x", 0.0)
    )
    hinge = int(env.glass_joint_ids[1 - env.fold_sequence.first])
    temple = int(env.model.jnt_bodyid[hinge])
    memory = {}
    for z, limit in [(0.18, 60), (0.11, 30)]:
        target = env.data.xpos[env.box_body_id].copy()
        target += env.data.xmat[env.box_body_id].reshape(3, 3)[:, 1] * 0.02
        target[2] += z
        for _ in range(limit):
            current_rot = Rotation.from_quat(env.data.xquat[body][[1, 2, 3, 0]])
            error_rot = (target_rot * current_rot.inv()).as_rotvec()
            correction = Rotation.from_rotvec(np.clip(0.15 * error_rot, -0.03, 0.03))
            pivot = centre()
            command[:3] = (
                pivot
                + correction.apply(command[:3] - pivot)
                + np.clip(0.2 * (target - pivot), -0.01, 0.01)
            )
            command[3:7] = (correction * Rotation.from_quat(command[3:7][[1, 2, 3, 0]])).as_quat()[
                [3, 0, 1, 2]
            ]
            if env.angles()[1 - env.fold_sequence.first] < 1.3:
                for finger, offset in [("ff", 0), ("mf", 4)]:
                    points = []
                    for contact in env.data.contact[: env.data.ncon]:
                        bodies = [int(env.model.geom_bodyid[g]) for g in contact.geom]
                        if temple not in bodies:
                            continue
                        other = bodies[1] if bodies[0] == temple else bodies[0]
                        if env.model.body(other).name.startswith(finger + "_"):
                            points.append((other, contact.pos.copy()))
                    if points:
                        finger_body, point = points[-1]
                        local = env.data.xmat[finger_body].reshape(3, 3).T @ (
                            point - env.data.xpos[finger_body]
                        )
                        memory[finger] = (finger_body, local)
                    elif finger in memory:
                        finger_body, local = memory[finger]
                        point = (
                            env.data.xpos[finger_body]
                            + env.data.xmat[finger_body].reshape(3, 3) @ local
                        )
                    else:
                        continue
                    axis = env.data.xaxis[hinge]
                    anchor = env.data.xanchor[hinge]
                    target_point = anchor + Rotation.from_rotvec(axis * 0.025).apply(point - anchor)
                    jac = np.zeros((3, env.model.nv))
                    mujoco.mj_jac(env.model, env.data, jac, None, point, finger_body)
                    indices = np.arange(offset, offset + 4)
                    dofs = env.model.jnt_dofadr[env.finger_joint_ids[indices]]
                    j = jac[:, dofs]
                    delta = j.T @ np.linalg.solve(j @ j.T + np.eye(3) * 1e-05, target_point - point)
                    command[7 + indices] += np.clip(delta, -0.04, 0.04)
                command[7:] = np.clip(
                    command[7:], env.action_space.low[7:], env.action_space.high[7:]
                )
            measured = adapter.noop_action()
            command[:3] = measured[:3] + np.clip(command[:3] - measured[:3], -0.1, 0.1)
            actual_rotation = Rotation.from_quat(measured[3:7][[1, 2, 3, 0]])
            requested_rotation = Rotation.from_quat(command[3:7][[1, 2, 3, 0]])
            tracking_rotation = (requested_rotation * actual_rotation.inv()).as_rotvec()
            length = np.linalg.norm(tracking_rotation)
            if length > 0.15:
                command[3:7] = (
                    Rotation.from_rotvec(tracking_rotation * 0.15 / length) * actual_rotation
                ).as_quat()[[3, 0, 1, 2]]
            if step(command):
                return
            if np.linalg.norm(target - centre()) < 0.008 and np.linalg.norm(error_rot) < 0.05:
                break
    held = command[7:].copy()
    opened = held.copy()
    opened[[1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15]] = 0
    opened[12] = 0.3
    all_opened = opened.copy()
    for fraction in np.linspace(0, 1, 25):
        command[7:] = (1 - fraction) * held + fraction * opened
        command[7:] = np.clip(command[7:], env.action_space.low[7:], env.action_space.high[7:])
        command[2] += 0.003
        if not adapter.info["placement"]["released"]:
            command[:2] += np.clip(0.08 * (target - centre())[:2], -0.002, 0.002)
        if step(command):
            return
    for _ in range(25):
        command[2] += 0.004
        if step(command):
            return
    command[7:] = np.clip(all_opened, env.action_space.low[7:], env.action_space.high[7:])
    while not step(command):
        pass


def solve(adapter, entry):
    """Run the condition's physical controller using the installed references."""
    import os

    from xsteer.paths import data_dir

    location = os.environ.get("XSTEER_DEXJOCO_ORDERED_GLASSES_REFERENCE")
    source = (
        Path(location) if location else data_dir("dexjoco", "raw") / "ordered_glasses_reference"
    )
    if adapter.env.condition == "A":
        solve_first_order(adapter, source / "A.npz")
    elif adapter.env.condition == "B":
        solve_second_order(adapter, source / "B.npz")
    else:
        raise ValueError("Unknown ordered glasses condition")
