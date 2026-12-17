"""Physical folding and release into either native receiving container."""

import json
import os
from pathlib import Path

import numpy as np

from platforms.dexjoco.geometry import visual_center
from xsteer.paths import data_dir


def solve(adapter, entry):
    from scipy.spatial.transform import Rotation

    location = os.environ.get("XSTEER_DEXJOCO_GLASSES_REFERENCE")
    source = Path(location) if location else data_dir("dexjoco", "raw") / "fold_glasses_reference"
    meta = json.loads((source / "result.json").read_text())
    env = adapter.env
    with np.load(source / "trajectory.npz") as trace:
        actions = trace["recorded_actions"].copy()
        body = meta["body_names"].index("glass")
        initial_position = trace["xpos"][0, body].copy()
        initial_quat = trace["xquat"][0, body].copy()
        reference_positions = trace["xpos"][:, body].copy()
        reference_quats = trace["xquat"][:, body].copy()
    source_rotation = Rotation.from_quat(initial_quat[[1, 2, 3, 0]])
    delta_rotation = (
        Rotation.from_quat(env.data.xquat[env.glass_body_id][[1, 2, 3, 0]]) * source_rotation.inv()
    )
    origin = env.data.xpos[env.glass_body_id].copy()
    prefix = actions[:520].copy()
    prefix[:, :3] = origin + delta_rotation.apply(prefix[:, :3] - initial_position)
    prefix[:, 3:7] = (
        delta_rotation * Rotation.from_quat(prefix[:, 3:7][:, [1, 2, 3, 0]])
    ).as_quat()[:, [3, 0, 1, 2]]

    def step(action):
        obs = adapter.step(action)
        return obs["terminated"] or obs["truncated"]

    def centre():
        return visual_center(env.model, env.data.geom_xpos, env.data.geom_xmat, env.glass_body_id)

    reference_rotations = Rotation.from_quat(reference_quats[:, [1, 2, 3, 0]])
    for index, action in enumerate(prefix):
        if index < 440:
            # Keep finger approaches aligned with the measured object while
            # folding. This changes controls, never object or joint states.
            current = Rotation.from_quat(env.data.xquat[env.glass_body_id][[1, 2, 3, 0]])
            correction = current * reference_rotations[index].inv()
            # Bucket transport tolerates the changed grasp produced by damped
            # folding feedback. Keep the case expert unchanged: the same change
            # regressed a previously solved case placement during validation.
            if env.condition == "B" and np.linalg.norm(delta_rotation.as_rotvec()) > np.deg2rad(5):
                drift = correction * delta_rotation.inv()
                correction = Rotation.from_rotvec(drift.as_rotvec() * 0.9) * delta_rotation
            action[:3] = env.data.xpos[env.glass_body_id] + correction.apply(
                actions[index, :3] - reference_positions[index]
            )
            action[3:7] = (
                correction * Rotation.from_quat(actions[index, 3:7][[1, 2, 3, 0]])
            ).as_quat()[[3, 0, 1, 2]]
        if step(action):
            return
    base = prefix[-1].copy()
    if env.condition == "B":
        lift = centre()
        lift[2] += 0.12
        for _ in range(60):
            base[:3] += np.clip((lift - centre()) * 0.12, -0.003, 0.003)
            if step(base):
                return
            if np.linalg.norm(lift - centre()) < 0.008:
                break
    pivot = centre()
    box_rotation = Rotation.from_matrix(env.data.xmat[env.box_body_id].reshape(3, 3))
    source_box = np.asarray(meta["source"]["replay_initial_values"]["orig_box_pose"])
    box_delta = box_rotation * Rotation.from_quat(source_box[3:][[1, 2, 3, 0]]).inv()
    angle = 0.6 + box_delta.as_rotvec()[2] - delta_rotation.as_rotvec()[2]
    turn_steps = 40
    if env.condition == "B":
        glass_rotation = env.data.xmat[env.glass_body_id].reshape(3, 3)
        bucket_rotation = env.data.xmat[env.bucket_body_id].reshape(3, 3)
        angle = np.arctan2(bucket_rotation[1, 0], bucket_rotation[0, 0]) - np.arctan2(
            glass_rotation[1, 0], glass_rotation[0, 0]
        )
        angle = (angle + np.pi / 2) % np.pi - np.pi / 2
        angle = angle - np.pi if angle >= 0 else angle + np.pi
        turn_steps = 120
    for k in range(turn_steps):
        yaw = Rotation.from_rotvec([0, 0, angle * (k + 1) / turn_steps])
        action = base.copy()
        action[:3] = pivot + yaw.apply(base[:3] - pivot)
        action[3:7] = (yaw * Rotation.from_quat(base[3:7][[1, 2, 3, 0]])).as_quat()[[3, 0, 1, 2]]
        if step(action):
            return
        if env.condition == "B" and k >= 40:
            wrist = env.model.joint("joint7")
            angle_now = float(env.data.qpos[wrist.qposadr][0])
            if min(angle_now - wrist.range[0], wrist.range[1] - angle_now) < 0.08:
                # The task accepts either orientation of the glasses inside the
                # container. Stop accumulating yaw at the measured wrist limit.
                action[:7] = adapter.noop_action()[:7]
                break
    box = env.data.xpos[env.box_body_id].copy()
    if env.condition == "A":
        local = np.zeros(3)
        local[env.region_axis] = env.region_sign * 0.05
        targets = []
        for height in [0.14, 0.10]:
            local[2] = height
            targets.append(box + box_rotation.apply(local))
    else:
        # Finger opening displaces the glasses toward the bucket's local +X
        # wall. Approach 3 cm toward local -X to leave release clearance; use
        # the measured bucket frame so this offset follows its orientation.
        bucket_rotation = env.data.xmat[env.bucket_body_id].reshape(3, 3)
        release_clearance = bucket_rotation @ np.array([-0.03, 0.0, 0.0])
        targets = [
            env.data.xpos[env.bucket_body_id].copy() + release_clearance + [0, 0, height]
            for height in [0.24, 0.14]
        ]
    for waypoint, target in enumerate(targets):
        limit = 45 if env.condition == "A" else (210 if waypoint == 0 else 80)
        for _ in range(limit):
            bound = 0.003 if env.condition == "A" else 0.005
            action[:3] += np.clip((target - centre()) * 0.12, -bound, bound)
            if env.condition == "B":
                wrist = env.model.joint("joint7")
                value = float(env.data.qpos[wrist.qposadr][0])
                direction = (
                    -1
                    if value > wrist.range[1] - 0.10
                    else (1 if value < wrist.range[0] + 0.10 else 0)
                )
                if direction:
                    adjustment = Rotation.from_rotvec(env.data.xaxis[wrist.id] * direction * 0.01)
                    action[3:7] = (
                        adjustment * Rotation.from_quat(action[3:7][[1, 2, 3, 0]])
                    ).as_quat()[[3, 0, 1, 2]]
            if step(action):
                return
            if env.condition == "B" and np.linalg.norm(target - centre()) < 0.008:
                break
        if env.condition == "B" and np.linalg.norm(target - centre()) >= 0.015:
            return
    # Bucket release holds the reached palm pose. Chasing the moving visual
    # centre while fingers open adds lateral hand motion and can tip the glasses
    # onto the rim. The case (A) retains its existing horizontal feedback.
    for fingers in actions[550:613, 7:]:
        action[7:] = fingers
        if env.condition == "A" and not adapter.info.get("placement", {}).get("released", False):
            # Hold the horizontal target during finger opening, then stop
            # tracking as soon as the measured hand contact ends.
            error = target - centre()
            error[2] = 0
            action[:3] += np.clip(error * 0.12, -0.003, 0.003)
        if step(action):
            return
    for _ in range(40):
        action[2] += 0.0025
        if step(action):
            return
    # Use the native episode time limit for settling, rather than ending early.
    while not step(action):
        pass
