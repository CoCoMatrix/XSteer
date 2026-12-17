"""Carry the native sprayer to a selected plant using robot actions only."""

import json
import os
from pathlib import Path

import numpy as np

from xsteer.paths import data_dir


def solve(adapter, entry):
    from dexjoco.envs.water_plant import TRIGGER_RELEASE
    from scipy.spatial.transform import Rotation

    location = os.environ.get("XSTEER_DEXJOCO_WATER_REFERENCE")
    source = Path(location) if location else data_dir("dexjoco", "raw") / "water_reference"
    meta = json.loads((source / "result.json").read_text())
    with np.load(source / "trajectory.npz") as trace:
        actions = trace["recorded_actions"].copy()
    env = adapter.env
    initial = np.asarray(meta["source"]["replay_initial_values"]["orig_spray_pose"])
    delta = env.data.jnt("spray_root").qpos[:3] - initial[:3]
    selected = env.data.xpos[env.plant_ids[env.selected_index]].copy()

    def step(action):
        obs = adapter.step(action)
        return obs["terminated"] or obs["truncated"]

    prefix_end = 200 if env.condition == "A" else 220
    for original in actions[:prefix_end]:
        action = original.copy()
        action[:3] += delta
        if step(action):
            return

    angle = -1.4 if env.condition == "A" else 0
    base = action.copy()
    pivot = env.data.xpos[env.spray_body_id].copy()
    if angle:
        for k in range(80):
            rotation = Rotation.from_rotvec([0, 0, angle * (k + 1) / 80])
            action[:3] = pivot + rotation.apply(base[:3] - pivot)
            action[3:7] = (rotation * Rotation.from_quat(base[3:7][[1, 2, 3, 0]])).as_quat()[
                [3, 0, 1, 2]
            ]
            if step(action):
                return
    rotation = Rotation.from_rotvec([0, 0, angle])
    aim = selected + np.array([-0.14, 0, 0.08])
    for _ in range(220):
        if (
            env.condition == "B"
            and not env.spray_hits_plant()
            and float(env.data.sensor("spray_joint_0_pos").data[0]) > TRIGGER_RELEASE
        ):
            # Ease the index proximal joint (ffj1) while carrying the sprayer.
            # The other fingers keep the grasp; native trigger scoring is unchanged.
            action[8] = max(0.35, action[8] - 0.025)
        error = aim - env.data.site_xpos[env.ref_site_id]
        action[:3] += np.clip(error * 0.10, -0.0025, 0.0025)
        if step(action):
            return
        if np.linalg.norm(error) < 0.025:
            break

    for original in np.r_[actions[prefix_end:], np.repeat(actions[-1:], 100, axis=0)]:
        action[7:] = original[7:]
        if angle:
            action[3:7] = (rotation * Rotation.from_quat(original[3:7][[1, 2, 3, 0]])).as_quat()[
                [3, 0, 1, 2]
            ]
        action[:3] += np.clip((aim - env.data.site_xpos[env.ref_site_id]) * 0.10, -0.0025, 0.0025)
        if step(action):
            return
