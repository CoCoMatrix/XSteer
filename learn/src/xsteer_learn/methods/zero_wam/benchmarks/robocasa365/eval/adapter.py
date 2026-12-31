"""Mobile manipulation with the original twelve-channel control order."""
import numpy as np
from evaluation.actions import quantiles

PLATFORM = "robocasa365"
WINDOW, CHUNK, ACTIONS_PER_FRAME = 16, 1, 4
SIZE = (128, 128)
CAMERAS = {"left": "robot0_agentview_left", "right": "robot0_agentview_right",
           "wrist": "robot0_eye_in_hand"}
SLOTS = list(range(5)) + list(range(14, 20)) + [28]
ACTION = "delta_ee"
RESIZE_AREA = True


def statistics(data):
    return quantiles(data, ["hand", "arm", "effector"], SLOTS)


def command(a, initial):
    # The paired IO below preserves the checkpoint's normalized control mode.
    a = np.clip(a, -1., 1.)
    return dict(delta_pose=a[5:11], gripper=(1 - a[11:12]) / 2,
                base_motion=a[:4], base_mode=a[4:5])


def native(action):
    return np.r_[action["delta_pose"], 1 - 2 * action["gripper"],
                 action["base_motion"], action["base_mode"]]


def environment():
    from platforms.robocasa365.adapter import RoboCasa365Adapter
    from platforms.robocasa365.policy_io import RoboCasa365PolicyIO

    class MobileIO(RoboCasa365PolicyIO):
        def action_from_standard(self, action):
            return native(action)

        def standard_observation(self, obs):
            # This policy uses the two side views and the wrist, never the center view.
            return dict(images={k: obs[v + "_image"] for k, v in CAMERAS.items()}, state={})

    env = RoboCasa365Adapter()
    return env, MobileIO(env)
