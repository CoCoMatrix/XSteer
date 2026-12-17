"""Physical grasp-and-press solver, retargeted from an official training episode."""

import os
from pathlib import Path

import numpy as np

from xsteer.paths import data_dir


def solve(adapter, entry):
    from scipy.spatial.transform import Rotation

    reference_path = os.environ.get("XSTEER_DEXJOCO_IPAD_REFERENCE")
    path = (
        Path(reference_path)
        if reference_path
        else data_dir("dexjoco", "raw") / "ipad_reference.npz"
    )
    with np.load(path) as archive:
        ref = {key: archive[key].copy() for key in archive.files}
    env = adapter.env
    rotation = Rotation.from_quat(env.data.xquat[env.ipad_body_id][[1, 2, 3, 0]])
    source_rotation = Rotation.from_quat(ref["initial_quat"][[1, 2, 3, 0]])
    delta_rotation = rotation * source_rotation.inv()
    origin = env.data.xpos[env.ipad_body_id].copy()
    prefix = ref["grasp_actions"].copy()
    for offset in [0, 23]:
        prefix[:, offset : offset + 3] = origin + delta_rotation.apply(
            prefix[:, offset : offset + 3] - ref["initial_position"]
        )
        q = prefix[:, offset + 3 : offset + 7]
        prefix[:, offset + 3 : offset + 7] = (
            delta_rotation * Rotation.from_quat(q[:, [1, 2, 3, 0]])
        ).as_quat()[:, [3, 0, 1, 2]]
    stopped = False

    def step(action):
        nonlocal stopped
        observation = adapter.step(action)
        stopped = bool(
            observation["terminated"]
            or observation["truncated"]
            or adapter.info.get("sequence_failure")
        )
        return stopped

    for action in prefix:
        if step(action):
            return
    last = prefix[-1].copy()
    local_orientation = Rotation.from_quat(ref["press_quat_local"])

    def target(digit, distance):
        r = Rotation.from_quat(env.data.xquat[env.ipad_body_id][[1, 2, 3, 0]])
        result = ref["press_action"].copy()
        result[23:] = prefix[-1, 23:]
        result[:3] = env.data.xpos[env.ipad_body_id] + r.apply(
            ref["press_position_local"]
            + ref["button_local"][digit - 1]
            - ref["button_local"][0]
            + ref["normal_local"] * distance
        )
        result[3:7] = (r * local_orientation).as_quat()[[3, 0, 1, 2]]
        return result

    for digit in env.required_password:
        start = last.copy()
        for k in range(35):
            last = target(digit, 0.045)
            last[:3] = start[:3] + (last[:3] - start[:3]) * ((k + 1) / 35)
            if step(last):
                return
        before = len(env.sequence.entered)
        for distance in np.linspace(0.045, -0.012, 65):
            last = target(digit, float(distance))
            if step(last):
                return
            if len(env.sequence.entered) > before:
                break
        if len(env.sequence.entered) == before:
            return
        for _ in range(18):
            last = target(digit, 0.045)
            if step(last):
                return
    for _ in range(55):
        if step(last):
            return
