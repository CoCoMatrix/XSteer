"""Physical folding and region placement with contact-safe release heights."""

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
            action[:3] = env.data.xpos[env.glass_body_id] + correction.apply(
                actions[index, :3] - reference_positions[index]
            )
            action[3:7] = (
                correction * Rotation.from_quat(actions[index, 3:7][[1, 2, 3, 0]])
            ).as_quat()[[3, 0, 1, 2]]
        if step(action):
            return
    base, pivot = prefix[-1].copy(), centre()
    box_rotation = Rotation.from_matrix(env.data.xmat[env.box_body_id].reshape(3, 3))
    source_box = np.asarray(meta["source"]["replay_initial_values"]["orig_box_pose"])
    box_delta = box_rotation * Rotation.from_quat(source_box[3:][[1, 2, 3, 0]]).inv()
    # The near-region release needs clearance from both adjacent case walls.
    yaw_bias = 0.7 if env.condition == "A" else 0.6
    angle = yaw_bias + box_delta.as_rotvec()[2] - delta_rotation.as_rotvec()[2]
    for k in range(40):
        yaw = Rotation.from_rotvec([0, 0, angle * (k + 1) / 40])
        action = base.copy()
        action[:3] = pivot + yaw.apply(base[:3] - pivot)
        action[3:7] = (yaw * Rotation.from_quat(base[3:7][[1, 2, 3, 0]])).as_quat()[[3, 0, 1, 2]]
        if step(action):
            return
    box = env.data.xpos[env.box_body_id].copy()
    local = np.zeros(3)
    local[env.region_axis] = env.region_sign * (0.04 if env.condition == "A" else -0.04)
    # The scene and scoring differ only in target region. The expert may choose
    # a higher release to keep the hand clear of the near wall.
    heights = [0.14, 0.10] if env.condition == "A" else [0.14, 0.10, 0.06, 0.03, 0.005, -0.006]
    for height in heights:
        local[2] = height
        target = box + box_rotation.apply(local)
        for _ in range(45):
            action[:3] += np.clip((target - centre()) * 0.12, -0.003, 0.003)
            if step(action):
                return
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
