"""Transport the block along either side of a randomly blocked corridor."""

import numpy as np

from .common import bounds, primitive_box
from .planning import PlanningTask


class ObstacleRoute(PlanningTask):
    """Mother task: place_a2b_left.
    Change: add a rigid barrier across the left or right low transport corridor.
    Success: the block rests fully on its destination pad, released and stationary.
    """

    strategies = ("left", "right")

    def load_actors(self):
        self.lane_x = {"left": -0.27 + self.xy[0], "right": -0.09 + self.xy[0]}
        self.block = primitive_box(
            self,
            "block",
            [*(self.xy + [-0.18, -0.23]), 0.765],
            [0.025] * 3,
            [0.85, 0.25, 0.15],
        )
        self.block.set_mass(0.04)
        self.pad = primitive_box(
            self,
            "pad",
            [*(self.xy + [-0.18, -0.008]), 0.744],
            [0.07, 0.065, 0.004],
            [0.15, 0.6, 0.3],
            static=True,
        )
        self.dynamic_objects = {"block": self.block}
        self.scene_objects = {**self.dynamic_objects, "pad": self.pad}
        if self.condition == "changed":
            self.barrier = primitive_box(
                self,
                "barrier",
                [self.lane_x[self.variant], -0.124 + self.xy[1], 0.795],
                [0.045, 0.014, 0.055],
                [0.25, 0.35, 0.7],
                static=True,
            )
            self.scene_objects["barrier"] = self.barrier

    def failed(self):
        return self.block.get_pose().p[2] > 0.79 and self.loaded_contact("barrier", ("block",))

    def stage_recovered(self):
        return self.block.get_pose().p[1] > self.xy[1] - 0.079

    def subgoal_status(self):
        return {**self._rubric(), "past_barrier": bool(self.stage_recovered())}

    def _rubric(self):
        corners = bounds(self.block)
        pad = self.pad.get_pose().p
        return {
            "fully_on_pad": bool(
                np.all(np.abs(corners[:, 0] - pad[0]) < 0.07)
                and np.all(np.abs(corners[:, 1] - pad[1]) < 0.065)
                and corners[:, 2].min() > pad[2]
            ),
            "supported": bool(self.check_actors_contact("block", "pad")),
            "released": self.released(),
            "stationary": self.stationary("block"),
        }
