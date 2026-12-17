"""Training-task catalog, camera and TCP helpers of the LIBERO scenes."""

import json
from pathlib import Path

import numpy as np

CATALOG = Path(__file__).parent / "examples"
TRAIN = {row["task"]: row for row in json.loads((CATALOG / "training_tasks.json").read_text())}


def camera(model, data, name, height, width):
    cam = model.camera(name).id
    pose = np.eye(4)
    pose[:3, :3] = data.cam_xmat[cam].reshape(3, 3) @ np.diag([1, -1, -1])
    pose[:3, 3] = data.cam_xpos[cam]
    f = height / (2 * np.tan(np.deg2rad(model.cam_fovy[cam]) / 2))
    return np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]]), pose


def tcp(model, data):
    import mujoco

    site = model.site("gripper0_grip_site").id
    quat = np.empty(4)
    mujoco.mju_mat2Quat(quat, data.site_xmat[site])
    return np.r_[data.site_xpos[site], quat]
