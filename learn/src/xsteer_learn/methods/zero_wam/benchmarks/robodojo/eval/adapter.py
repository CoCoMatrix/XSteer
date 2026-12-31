"""Absolute ARX joint positions and two independent opening fractions."""
import numpy as np
from evaluation.actions import quantiles

PLATFORM = "robodojo"
WINDOW, CHUNK, ACTIONS_PER_FRAME = 64, 1, 4
SIZE = (128, 128)
CAMERAS = {"head": "cam_high", "left_wrist": "cam_left_wrist", "right_wrist": "cam_right_wrist"}
SLOTS = list(range(14, 26)) + [28, 29]
ACTION = "joint"
RESIZE_AREA = True


def statistics(data):
    return quantiles(data, ["arm", "effector"], SLOTS)


def command(a, initial):
    return dict(left_joint_pos=a[:6], right_joint_pos=a[6:12],
                left_gripper=np.clip(a[12:13], 0, 1), right_gripper=np.clip(a[13:14], 0, 1))


def environment():
    from platforms.robodojo.adapter import RoboDojoAdapter
    from platforms.robodojo.policy_io import RoboDojoPolicyIO
    env = RoboDojoAdapter(control_mode="joint")
    return env, RoboDojoPolicyIO(env)


def unstable_reset(error):
    import traceback
    frames = traceback.extract_tb(error.__traceback__)
    return (type(error).__name__ == "UnStableError"
            and "All scene Unstable Error" in str(error)
            and any(f.name == "reset" for f in frames)
            and any(f.name == "setup_scene" for f in frames))
