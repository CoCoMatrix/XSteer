"""Native base position and yaw used by the planning tasks."""

import numpy as np


def base_pose(env):
    body = env.sim.model.body_name2id("mobilebase0_base")
    mat = env.sim.data.body_xmat[body].reshape(3, 3)
    return np.r_[env.sim.data.body_xpos[body, :2], np.arctan2(mat[1, 0], mat[0, 0])]
