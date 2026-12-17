"""Spatial: throw the bottles away starting from the leftmost or the rightmost one."""

import numpy as np
from task.RoboDojo.tasks.put_bottles_into_dustbin import put_bottles_into_dustbin
from transforms3d.quaternions import quat2mat

from platforms.robodojo.tasks._spatial_instructions import put_bottles_into_dustbin as instruction
from platforms.robodojo.tasks._spatial_task import (
    SpatialOrderMixin,
    bbox,
    require_success,
    set_pose,
    settle,
)

BOTTLES = ("bottle0", "bottle1", "bottle2", "bottle3")


class put_bottles_into_dustbin_spatial(SpatialOrderMixin, put_bottles_into_dustbin):
    """Mother: put_bottles_into_dustbin. Change: the start side fixes the bottle order.

    Success: native success + bottles first satisfy the mother's per-bottle
    ``is_A_on_B_bottom`` check in left-to-right (A) or right-to-left (B) order.
    """

    def spatial_items(self):
        return list(BOTTLES)

    def item_done(self, label):
        return bool(self.reward_manager.check_once(self._bottle_checks(label)[0], 0))

    def gen_instruction(self, env_idx):
        return [instruction(self.start_side)]

    def gen_detailed_instruction(self, env_idx):
        return instruction(self.start_side)


def solve(adapter, entry):
    """State fixture: drop each bottle into the dustbin opening, in the required order."""
    env = adapter.env
    p, q = env.pose("dustbin")
    corners = bbox(env, "dustbin") @ quat2mat(q).T + p
    center = (corners.min(0) + corners.max(0)) / 2
    top = corners[:, 2].max()
    for i, label in enumerate(env.required_order()):
        offset = np.array([(-1) ** i * 0.02, 0.02 * (i - 1.5), 0.0])
        lift = -bbox(env, label)[:, 2].min()
        set_pose(
            env,
            label,
            [center[0] + offset[0], center[1] + offset[1], top + lift + 0.02],
            [1, 0, 0, 0],
        )
        settle(adapter, 50)
    settle(adapter, 30)
    require_success(adapter, entry, "put_bottles_into_dustbin_spatial")
