"""Physical grasp, side transport, pose alignment and downward hammer strikes."""

import json
import os
from pathlib import Path

import numpy as np

from platforms.dexjoco.geometry import visual_center
from xsteer.paths import data_dir


def solve(adapter, entry):
    from scipy.spatial.transform import Rotation

    location = os.environ.get("XSTEER_DEXJOCO_HAMMER_REFERENCE")
    source = Path(location) if location else data_dir("dexjoco", "raw") / "hammer_reference"
    meta = json.loads((source / "result.json").read_text())
    with np.load(source / "trajectory.npz") as archive:
        trace = {
            key: archive[key].copy()
            for key in ("recorded_actions", "measured_state", "xpos", "xquat", "geom_xpos")
        }
    actions = trace["recorded_actions"]
    env = adapter.env
    body = env.hammer_body_id
    ref_body = meta["body_names"].index("hammer_body")
    delta = (
        Rotation.from_quat(env.data.xquat[body][[1, 2, 3, 0]])
        * Rotation.from_quat(trace["xquat"][0, ref_body][[1, 2, 3, 0]]).inv()
    )
    origin = env.data.xpos[body].copy()
    prefix = actions[:100].copy()
    prefix[:, :3] = origin + delta.apply(prefix[:, :3] - trace["xpos"][0, ref_body])
    prefix[:, 3:7] = (delta * Rotation.from_quat(prefix[:, 3:7][:, [1, 2, 3, 0]])).as_quat()[
        :, [3, 0, 1, 2]
    ]

    def step(command):
        observation = adapter.step(command)
        return observation["terminated"] or observation["truncated"]

    def centre():
        return visual_center(env.model, env.data.geom_xpos, env.data.geom_xmat, body)

    # Raise only the empty-hand approach; preserve the timing and finger
    # controls of the original grasp after the approach correction fades out.
    for index, command in enumerate(prefix):
        command = command.copy()
        if index < 75:
            command[2] += 0.20 * np.sin(np.pi * index / 75) ** 2
        if step(command):
            return
    command = prefix[-1].copy()
    command[:7] = env.observation()["agent_pos"][:7]
    start = centre()
    bounds = np.asarray(adapter.info["route"]["tool_bounds"])
    offsets = bounds - start
    x = (
        env.route.low[0] - 0.025 - offsets[1, 0]
        if env.route.sign < 0
        else env.route.high[0] + 0.025 - offsets[0, 0]
    )
    table = env.model.geom("table_collision").id
    height_delta = env.data.geom_xpos[table, 2] - trace["geom_xpos"][0, table, 2]
    lift_z = 1.25 + height_delta
    goal_y = float(env.nail_initial_position[1]) + 0.022
    waypoints = [
        [start[0], start[1] - 0.02, start[2]],
        [start[0], start[1] - 0.02, lift_z],
        [x, start[1] - 0.02, lift_z],
        [x, goal_y, lift_z],
    ]

    def side_clear():
        fact = adapter.info["route"]
        envelopes = [np.asarray(fact[key]) for key in ("tool_bounds", "hand_bounds")]
        return fact["held"] and all(
            bounds[1, 1] < env.route.low[1] - 0.005
            and (
                bounds[1, 0] < env.route.low[0] - 0.01
                if env.route.sign < 0
                else bounds[0, 0] > env.route.high[0] + 0.01
            )
            for bounds in envelopes
        )

    for waypoint_index, target in enumerate(map(np.asarray, waypoints)):
        for _ in range(200):
            if waypoint_index == 2 and env.route.sign > 0:
                fact = adapter.info["route"]
                front = max(fact[key][1][1] for key in ("tool_bounds", "hand_bounds"))
                # Stay fully behind the guard while avoiding an unnecessarily
                # far-back wrist target that exhausts the arm's lateral reach.
                target[1] = centre()[1] + env.route.low[1] - 0.025 - front
            command[:3] += np.clip(0.06 * (target - centre()), -0.004, 0.004)
            if step(command):
                return
            reached = (
                side_clear()
                if waypoint_index == 2 and env.route.sign > 0
                else np.linalg.norm(target - centre()) < 0.012
            )
            if reached:
                break
        if waypoint_index == 2 and env.route.sign > 0:
            if not side_clear():
                return
        elif np.linalg.norm(target - centre()) > 0.025:
            return
    target_pos = trace["xpos"][190, ref_body].copy()
    target_pos[:2] += env.nail_initial_position[:2] - trace["geom_xpos"][190, env.face_geom_id, :2]
    target_pos[2] += height_delta
    target_rot = Rotation.from_quat(trace["xquat"][190, ref_body][[1, 2, 3, 0]])
    for _ in range(180):
        current_pos = env.data.xpos[body].copy()
        current_rot = Rotation.from_quat(env.data.xquat[body][[1, 2, 3, 0]])
        error_rot = (target_rot * current_rot.inv()).as_rotvec()
        correction = Rotation.from_rotvec(np.clip(0.06 * error_rot, -0.015, 0.015))
        command[:3] = (
            current_pos
            + correction.apply(command[:3] - current_pos)
            + np.clip(0.06 * (target_pos - current_pos), -0.003, 0.003)
        )
        command[3:7] = (correction * Rotation.from_quat(command[3:7][[1, 2, 3, 0]])).as_quat()[
            [3, 0, 1, 2]
        ]
        if step(command):
            return
        if (
            np.linalg.norm(target_pos - env.data.xpos[body]) < 0.005
            and np.linalg.norm(error_rot) < 0.04
        ):
            break
    for _ in range(3):
        for _ in range(40):
            command[2] -= 0.008
            error = env.data.xpos[env.nail_body_id, :2] - env.data.geom_xpos[env.face_geom_id, :2]
            command[:2] += np.clip(0.05 * error, -0.0015, 0.0015)
            if step(command):
                return
        for _ in range(40):
            command[2] += 0.008
            if step(command):
                return
    for _ in range(100):
        if step(command):
            return
