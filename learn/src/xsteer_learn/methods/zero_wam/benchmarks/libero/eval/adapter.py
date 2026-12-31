"""The two upright views and normalized OSC controls used by LIBERO."""
import numpy as np
from evaluation.actions import quantiles

PLATFORM = "libero"
WINDOW, CHUNK, ACTIONS_PER_FRAME = 64, 1, 4
SIZE = (128, 128)
CAMERAS = {"front": "agentview_image", "wrist": "robot0_eye_in_hand_image"}
SLOTS = list(range(14, 20)) + [28]
ACTION = "delta_ee"
RESIZE_AREA = False


def statistics(data):
    return quantiles(data, ["arm", "effector"], SLOTS)


def command(a, initial):
    scale = np.array([0.05] * 3 + [0.5] * 3)
    return dict(delta_pose=scale * np.clip(a[:6], -1, 1),
                gripper=(1 - np.clip(a[6:7], -1, 1)) / 2)


def environment():
    from platforms.libero.adapter import LiberoAdapter
    from platforms.libero.policy_io import LiberoPolicyIO
    env = LiberoAdapter()
    return env, LiberoPolicyIO(env)
