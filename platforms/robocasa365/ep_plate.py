"""Seeded rack-to-hand preparation and public OSC plate insertion references."""

import numpy as np
from scipy.spatial.transform import Rotation

from .policy_io import RoboCasa365PolicyIO


def rack_frame(env):
    model, data = env.sim.model, env.sim.data
    joint = model.joint_name2id(env.dishwasher._joint_names["rack"])
    rack = model.jnt_bodyid[joint]
    return data.body_xpos[rack].copy(), data.body_xmat[rack].reshape(3, 3).copy()


def servo(adapter, goal, orientation, grip, steps, observe=None):
    env = adapter.env
    io = RoboCasa365PolicyIO(adapter)
    for _ in range(steps):
        frame = io.frames()
        cmd = np.zeros(env.action_dim)
        cmd[:3] = np.clip(30 * frame.controller_rot.T @ (goal - frame.eef_pos), -1, 1)
        error = Rotation.from_matrix(orientation @ frame.eef_rot.T).as_rotvec()
        cmd[3:6] = np.clip(4 * frame.controller_rot.T @ error, -1, 1)
        cmd[6], cmd[-1] = grip, -1
        env.step(cmd)
        if observe is not None:
            observe()


def prepare_plate(adapter, seed):
    env = adapter.env
    center, frame = rack_frame(env)
    plate = env.objects["plate"]
    radius = np.ptp(np.asarray(plate.get_bbox_points())[:, 0]) / 2
    # Set up a free plate at rest in a neighboring real slot, before robot motion.
    pos = center + frame @ [0.126, -0.166, 0.029 + radius]
    angle = 90 - 3 * (seed % 2)
    rotation = Rotation.from_matrix(frame) * Rotation.from_euler("y", angle, degrees=True)
    env.sim.data.set_joint_qpos(plate.joints[0], np.r_[pos, rotation.as_quat()[[3, 0, 1, 2]]])
    env.sim.data.set_joint_qvel(plate.joints[0], np.zeros(6))
    env.sim.forward()
    hold = np.zeros(env.action_dim)
    hold[-1] = -1
    for _ in range(30):
        env.step(hold)
    idx = env.obj_body_id["plate"]
    goal = env.sim.data.body_xpos[idx].copy() + [0, 0, radius - 0.017]
    rot = frame @ np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]])
    servo(adapter, goal + [0, 0, 0.13], rot, -1, 65)
    servo(adapter, goal, rot, -1, 65)
    servo(adapter, goal, rot, 1, 15)
    for height in (0.025, 0.055, 0.105):
        servo(adapter, goal + frame @ [0, -0.025, height], rot, 1, 50)
    if not env._check_grasp(env.robots[0].gripper, plate) or env.dishwasher.check_rack_contact(
        env, "plate"
    ):
        raise RuntimeError(f"Plate did not lift clear of the rack on seed {seed}")


def insert_plate(adapter, offset=0.0, observe=None):
    env = adapter.env
    center, frame = rack_frame(env)
    idx = env.obj_body_id["plate"]
    hand = RoboCasa365PolicyIO(adapter).frames()
    grip_offset = hand.eef_pos - env.sim.data.body_xpos[idx]
    radius = np.ptp(np.asarray(env.objects["plate"].get_bbox_points())[:, 0]) / 2
    rot = frame @ np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]])
    target = center + frame @ [offset, -0.135, 0.029 + radius] + grip_offset
    servo(adapter, target + [0, 0, 0.115], rot, 1, 65, observe)
    servo(adapter, target, rot, 1, 65, observe)
    servo(adapter, target, rot, -1, 25, observe)
    servo(adapter, target + [0, 0, 0.06], rot, -1, 25, observe)
