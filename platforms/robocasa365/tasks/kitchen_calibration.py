"""Changed conditions for the RoboCasa planning and execution pilot."""

from xml.etree import ElementTree as ET

import numpy as np
from robocasa.environments.kitchen.atomic.kitchen_pick_place import PickPlaceFridgeDrawerToShelf
from robocasa.environments.kitchen.composite.loading_fridge.load_prepared_food import (
    LoadPreparedFood,
)
from robocasa.environments.kitchen.composite.restocking_supplies.restock_bowls import RestockBowls
from robocasa.utils import object_utils as OU
from robocasa.utils.env_utils import compute_robot_base_placement_pose

from .ep_physics import released_and_still, supported_by


class RCLowFridgeShelf(PickPlaceFridgeDrawerToShelf):
    """Place a slender object under a low shelf, with the gripper still free to withdraw."""

    def _get_obj_cfgs(self):
        target, distractor = super()._get_obj_cfgs()
        target.update(obj_groups="cucumber")
        target["placement"]["rotation"] = np.deg2rad(12)
        distractor["placement"]["sample_region_kwargs"]["rack_index"] = -1
        return [target, distractor]

    def _load_model(self, *args, **kwargs):
        super()._load_model(*args, **kwargs)
        root = self.model.worldbody
        if root.find("body[@name='pilot_shelf']") is not None:
            return
        regions = self.fridge.get_reset_regions(self, rack_index=-2)
        if regions.keys() == self.fridge.get_reset_regions(self, rack_index=-1).keys():
            raise ValueError("The pilot requires two distinct fridge shelves")
        (region,) = regions.values()
        center = OU.get_pos_after_rel_offset(self.fridge, np.array(region["offset"]))
        center[2] += 0.085
        body = ET.SubElement(
            root,
            "body",
            name="pilot_shelf",
            pos=" ".join(map(str, center)),
            euler=f"0 0 {self.fridge.rot}",
        )
        width, depth = np.array(region["size"]) * 0.49
        for group in (0, 1):
            ET.SubElement(
                body,
                "geom",
                name=f"pilot_shelf_{group}",
                type="box",
                size=f"{width} {depth} 0.004",
                group=str(group),
                rgba=".62 .76 .84 1",
                contype=str(int(group == 0)),
                conaffinity=str(int(group == 0)),
            )

    def get_ep_meta(self):
        meta = super().get_ep_meta()
        meta["lang"] = (
            "Take the cucumber from the fridge drawer and put it on the shelf "
            "directly below the blue insert."
        )
        return meta

    def _check_success(self):
        sim = self.sim
        insert = sim.model.geom_name2id("pilot_shelf_0")
        center = sim.data.geom_xpos[insert]
        half = sim.model.geom_size[insert]
        pos = sim.data.body_xpos[self.obj_body_id["obj"]]
        local = sim.data.geom_xmat[insert].reshape(3, 3).T @ (pos - center)
        return (
            np.all(np.abs(local[:2]) <= half[:2])
            and local[2] < -half[2]
            and self.fridge.check_rack_contact(self, "obj", compartment="fridge", rack_index=-2)
            and supported_by(self, "obj", self.fridge.naming_prefix, center[2] - 0.085)
            and released_and_still(self, "obj")
        )


class RCCrowdedPreparedFood(LoadPreparedFood):
    """Arrange the existing target-shelf items near the front of the door compartment."""

    def _get_obj_cfgs(self):
        cfgs = super()._get_obj_cfgs()
        suffix = "top" if self.target_rack_index == -1 else "second"
        for cfg in cfgs:
            if cfg["name"] in {f"existing_item1_{suffix}", f"existing_item2_{suffix}"}:
                cfg["placement"]["pos"] = (cfg["placement"]["pos"][0] * 0.5, -1.0)
                cfg["placement"]["size"] = (0.32, 0.18)
        return cfgs

    def _check_success(self):
        return (
            super()._check_success()
            and released_and_still(self, "tupperware")
            and supported_by(self, "tupperware", self.fridge.naming_prefix)
        )


class RCOffsetRestockBowls(RestockBowls):
    """Start beside one door leaf, keeping RoboCasa's collision-checked spawn sampling."""

    def _load_model(self, *args, **kwargs):
        super()._load_model(*args, **kwargs)
        self.init_robot_base_pos_anchor, self.init_robot_base_ori_anchor = (
            compute_robot_base_placement_pose(self, self.cab, offset=(0.30, -0.06))
        )

    def _check_success(self):
        if not super()._check_success():
            return False
        # Either bowl can also support the other in a legal nested placement.
        bowls = ("obj1", "obj2")
        direct = {b for b in bowls if supported_by(self, b, self.cab.naming_prefix)}
        return all(
            released_and_still(self, b)
            and (
                b in direct
                or any(supported_by(self, b, self.objects[d].naming_prefix) for d in direct)
            )
            for b in bowls
        )
