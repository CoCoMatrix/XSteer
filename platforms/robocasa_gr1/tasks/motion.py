"""Motion candidate environments."""

import xml.etree.ElementTree as ET

import numpy as np
from robocasa.environments.tabletop.tabletop_cabinet_pnp import (
    PnPBottleToCabinetClose,
    PnPWineToCabinetClose,
)
from robocasa.environments.tabletop.tabletop_drawer_pnp import (
    PnPCanToDrawerClose,
    PnPCupToDrawerClose,
)
from robocasa.environments.tabletop.tabletop_microwave_pnp import (
    PnPMilkToMicrowaveClose,
    PnPPotatoToMicrowaveClose,
)

from .catalog import specification
from .common import HistoryMixin, move, pose


def trajectory_obstacles(mode, counter):
    """Return the obstacle boxes in the native tabletop frame."""
    top = counter.pos[2] + counter.size[2] / 2
    x, y = counter.pos[:2]
    if mode == "detour":
        # The recorded right-arm path reaches the right-front corner of the
        # microwave's door sweep. Keep the panel outside the door's travel.
        return [("xsteer_obstacle", (x + 0.368, y - 0.264, top + 0.696), (0.04, 0.009, 0.694), 0.6)]

    # The recorded can transfers cross diagonally from the left spawn to
    # the open drawer. Keep clearance for the drawer and both resting arms.
    origin = np.array([x - 0.107, y - 0.125])
    yaw = np.arccos(0.35)
    tangent = np.array([-np.sin(yaw), np.cos(yaw)])
    right_end = origin - 1.55 * tangent
    step = origin + tangent * ((x + 0.11 - origin[0]) / tangent[0])
    bend = origin + tangent * ((x - 0.32 - origin[0]) / tangent[0])
    left_end = np.array([x - 1.40, y - 0.23])
    half_width = 0.008

    def section(name, start, end, low, high):
        center = (start + end) / 2
        axis = end - start
        return (
            name,
            (*center, (low + high) / 2),
            (half_width, np.linalg.norm(axis) / 2 + half_width, (high - low) / 2),
            np.arctan2(-axis[0], axis[1]),
        )

    # Lower the robot-side section to clear the resting right hand. The bend
    # clears back-edge clutter, and floor skirts close the gaps off the table.
    front = y - counter.size[1] / 2 - 0.012
    right_edge = origin + tangent * ((front - origin[1]) / tangent[1])
    left = x - counter.size[0] / 2 - 0.012
    left_edge = bend + (left_end - bend) * ((left - bend[0]) / (left_end[0] - bend[0]))
    return [
        section("xsteer_obstacle", step, bend, top + 0.002, top + 0.32),
        section("xsteer_obstacle_low", right_end, step, top + 0.002, top + 0.12),
        section("xsteer_obstacle_return", bend, left_end, top + 0.002, top + 0.32),
        section("xsteer_obstacle_front", right_end, right_edge, 0.007, top + 0.005),
        section("xsteer_obstacle_left", left_edge, left_end, 0.007, top + 0.005),
    ]


def add_motion_box(worldbody, name, center, size, yaw=0):
    ET.SubElement(
        worldbody,
        "geom",
        name=name,
        type="box",
        size=" ".join(map(str, size)),
        pos=" ".join(map(str, center)),
        quat=f"{np.cos(yaw / 2)} 0 0 {np.sin(yaw / 2)}",
        rgba=".62 .42 .21 1",
        group="1",
        contype="1",
        conaffinity="1",
        friction="1 .005 .0001",
    )


class MotionMixin(HistoryMixin):
    def __init__(self, *args, variant="A", **kwargs):
        if variant not in ("A", "B"):
            raise ValueError("variant must be A or B")
        self.spec = specification(type(self).__name__)
        self.variant = variant
        self.required_hand = {"left_only": "left", "right_only": "right"}.get(self.spec["mode"])
        self.obstacle_geoms = []
        if self.spec["mode"] not in ("detour", "over_rail"):
            kwargs.update(use_distractors=False, distractor_config=None)
        super().__init__(*args, **kwargs)

    def _load_model(self):
        super()._load_model()
        self.obstacle_geoms = []
        mode = self.spec["mode"]
        if mode == "sideways":
            return
        if mode in ("detour", "over_rail"):
            for name, center, size, yaw in trajectory_obstacles(mode, self.counter):
                add_motion_box(self.model.worldbody, name, center, size, yaw)
                self.obstacle_geoms.append(name)
            return

        p = np.array(self.object_placements["obj"][0]).copy()
        top = self.counter.pos[2] + self.counter.size[2] / 2
        center = p.copy()
        if mode == "raised":
            size = (0.10, 0.10, 0.04)
            center[2] = top + 0.04
            # Set the spawn before the native reset settles the cup.
            _, quat, obj = self.object_placements["obj"]
            self.object_placements["obj"] = (p + [0, 0, 2 * size[2]], quat, obj)
        else:
            size = (0.025, 0.17, 0.16)
            center[0] += 0.12 if mode == "left_only" else -0.12
            center[2] = top + 0.16
        name = "xsteer_support" if mode == "raised" else "xsteer_obstacle"
        add_motion_box(self.model.worldbody, name, center, size)
        if mode != "raised":
            self.obstacle_geoms = [name]

    def _reset_internal(self):
        super()._reset_internal()
        mode = self.spec["mode"]
        if mode == "sideways":
            p = pose(self, "obj")
            q = np.array([np.sqrt(0.5), 0, np.sqrt(0.5), 0])
            points = self.objects["obj"].get_bbox_points(trans=np.zeros(3), rot=q[[1, 2, 3, 0]])
            p[2] = (
                self.counter.pos[2] + self.counter.size[2] / 2 - min(v[2] for v in points) + 0.002
            )
            move(self, "obj", p[:3], q)
        self.reset_task_history()

    def _check_success(self):
        return bool(
            super()._check_success()
            and not self.collision_failed
            and (self.required_hand is None or (self.correct_hand and not self.wrong_hand))
        )


class GR1_motion_cup_raised(MotionMixin, PnPCupToDrawerClose):
    """Mother task: PnPCupToDrawerClose.
    Change: Raise the cup on a block.
    Success: native PnPCupToDrawerClose success + the raised start at reset.
    """


class GR1_motion_bottle_sideways(MotionMixin, PnPBottleToCabinetClose):
    """Mother task: PnPBottleToCabinetClose.
    Change: Start the bottle on its side.
    Success: native PnPBottleToCabinetClose success + the sideways start at reset.
    """


class GR1_motion_milk_detour(MotionMixin, PnPMilkToMicrowaveClose):
    """Mother task: PnPMilkToMicrowaveClose.
    Change: Add a panel across the default arm approach, outside the door sweep.
    Success: native PnPMilkToMicrowaveClose success + latched obstacle avoidance.
    """


class GR1_motion_can_over_rail(MotionMixin, PnPCanToDrawerClose):
    """Mother task: PnPCanToDrawerClose.
    Change: Put a rail across the reachable lateral approach to the open drawer.
    Success: native PnPCanToDrawerClose success + latched obstacle avoidance.
    """


class GR1_motion_potato_left_only(MotionMixin, PnPPotatoToMicrowaveClose):
    """Mother task: PnPPotatoToMicrowaveClose.
    Change: Add an obstacle on the right side of the source.
    Success: native PnPPotatoToMicrowaveClose success + left-hand grasp only, no obstacle contact.
    """


class GR1_motion_wine_right_only(MotionMixin, PnPWineToCabinetClose):
    """Mother task: PnPWineToCabinetClose.
    Change: Add an obstacle on the left side of the source.
    Success: native PnPWineToCabinetClose success + right-hand grasp only, no obstacle contact.
    """
