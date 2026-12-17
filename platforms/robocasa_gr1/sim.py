"""Camera and hand geometry of the GR1 egoview, shared by the adapter and policy I/O."""

import math

import numpy as np

CAMERA = "egoview"
HANDS = ("left", "right")

# Grasp centre in the rigid palm frame, in metres (coordinate-wise median over the demonstrations).
GRASP_CENTER_PALM_M = {
    "left": (0.015516966447, -0.063663728106, -0.089177042916),
    "right": (0.010863859211, 0.074441777625, -0.090730522227),
}

WIDTH, HEIGHT = 1280, 800
SIZE = 256
LETTERBOX_ROWS = math.ceil(120 * SIZE / 720)
AXES = np.diag([1, -1, -1])
SCALE_X, SCALE_Y = SIZE / 1020, (480 / 460) * (SIZE / 720)
IMAGE_TRANSFORM = np.array(
    [
        [SCALE_X, 0, -110 * SCALE_X + (SCALE_X - 1) / 2],
        [0, SCALE_Y, -310 * SCALE_Y + 120 * SIZE / 720 + (SCALE_Y - 1) / 2],
        [0, 0, 1],
    ]
)


def camera_intrinsics(model, camera_id):
    fovy = model.cam_fovy[camera_id]
    focal = HEIGHT / (2 * np.tan(np.deg2rad(fovy) / 2))
    native = np.array([[focal, 0, (WIDTH - 1) / 2], [0, focal, (HEIGHT - 1) / 2], [0, 0, 1]])
    return IMAGE_TRANSFORM @ native


def camera_pose(data, camera_id):
    pose = np.eye(4)
    pose[:3, :3] = data.cam_xmat[camera_id].reshape(3, 3) @ AXES
    pose[:3, 3] = data.cam_xpos[camera_id]
    return pose


def palm_ids(model):
    return {side: model.body(f"gripper0_{side}_{side[0]}_palm").id for side in HANDS}


def tcp(data, body, side):
    rotation = data.xmat[body].reshape(3, 3)
    position = data.xpos[body] + rotation @ GRASP_CENTER_PALM_M[side]
    return np.r_[position, data.xquat[body]]
