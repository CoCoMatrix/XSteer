"""Retarget native food-grasp and bucket-lift robot actions without state writes."""

import json
import os
from pathlib import Path

import numpy as np

from xsteer.paths import data_dir


def solve(adapter, entry):
    reference = os.environ.get("XSTEER_DEXJOCO_FOOD_REFERENCE")
    path = Path(reference) if reference else data_dir("dexjoco", "raw") / "pick_bucket"
    initial = json.loads((path / "result.json").read_text())["source"]["replay_initial_values"]
    with np.load(path / "trajectory.npz") as archive:
        actions = archive["recorded_actions"].copy()
    env = adapter.env
    food_offset = env.data.xpos[env.food_ids[env.selected_index]] - np.asarray(
        initial["orig_boxed_food_pose"][:3]
    )
    bucket_offset = env.data.xpos[env.bucket_body_id] - np.asarray(initial["orig_bucket_pose"][:3])
    for index, action in enumerate(actions):
        approach = min(index / 80, 1.0)
        grasp_weight = np.clip((300 - index) / 100, 0, 1)
        action[:3] += approach * (grasp_weight * food_offset + (1 - grasp_weight) * bucket_offset)
        observation = adapter.step(action)
        if observation["terminated"] or observation["truncated"]:
            return
    # The demonstration can end before the retargeted bucket settles above the
    # native lift threshold. Hold its final command for at most two seconds.
    for _ in range(100):
        observation = adapter.step(actions[-1])
        if observation["terminated"] or observation["truncated"]:
            return
