"""Stage 1 development scenes on official articulated kitchen assets."""

from xml.etree import ElementTree as ET

import numpy as np
from robocasa.environments.kitchen.atomic.kitchen_pick_place import PickPlaceCabinetToCounter
from robocasa.environments.kitchen.composite.organizing_dishes_and_containers import (
    stack_bowls_cabinet,
)
from robocasa.utils import object_utils as OU

from .adaptation import RCDishwasherPrep
from .ep_physics import released_and_still, supported_by


class _CabinetClearance:
    def _load_model(self, *args, **kwargs):
        super()._load_model(*args, **kwargs)
        root = self.model.worldbody
        if root.find("body[@name='ep_insert']") is not None:
            return
        regions = self.cab.get_reset_regions(self)
        reg = min(regions.values(), key=lambda r: r["offset"][2])
        pos = OU.get_pos_after_rel_offset(self.cab, np.array(reg["offset"]))
        pos[2] += self.rng.uniform(*self.clearance) + 0.004
        body = ET.SubElement(
            root, "body", name="ep_insert", pos=" ".join(map(str, pos)), euler=f"0 0 {self.cab.rot}"
        )
        w, d = np.asarray(reg["size"]) * 0.48
        for group in (0, 1):
            ET.SubElement(
                body,
                "geom",
                type="box",
                size=f"{w} {d} 0.004",
                group=str(group),
                rgba=".4 .55 .68 1",
                contype=str(1 - group),
                conaffinity=str(1 - group),
            )


class RCNarrowExtraction(PickPlaceCabinetToCounter):
    """A shallow retaining lip at the front edge requires a lift during withdrawal."""

    def _load_model(self, *args, **kwargs):
        super()._load_model(*args, **kwargs)
        root = self.model.worldbody
        if root.find("body[@name='ep_insert']") is not None:
            return
        reg = min(self.cab.get_reset_regions(self).values(), key=lambda r: r["offset"][2])
        offset = np.array(reg["offset"])
        offset[1] -= reg["size"][1] / 2 - 0.006
        half_height = self.rng.uniform(0.009, 0.014)
        offset[2] += half_height
        center = OU.get_pos_after_rel_offset(self.cab, offset)
        body = ET.SubElement(
            root,
            "body",
            name="ep_insert",
            pos=" ".join(map(str, center)),
            euler=f"0 0 {self.cab.rot}",
        )
        for group in (0, 1):
            ET.SubElement(
                body,
                "geom",
                name=f"ep_lip_{group}",
                type="box",
                size=f"{reg['size'][0] * 0.49} 0.006 {half_height}",
                group=str(group),
                rgba=".4 .55 .68 1",
                contype=str(1 - group),
                conaffinity=str(1 - group),
            )

    def _check_success(self):
        return supported_by(self, "obj", self.counter.naming_prefix) and released_and_still(
            self, "obj"
        )


class RCStackBowls(_CabinetClearance, stack_bowls_cabinet.StackBowlsCabinet):
    clearance = (0.150, 0.160)

    @property
    def cab(self):
        return self.cabinet

    def get_ep_meta(self):
        meta = super().get_ep_meta()
        meta["lang"] = "Store the two bowls nested together below the blue cabinet shelf."
        return meta

    def _check_success(self):
        data = self.sim.data
        lower, upper = sorted(
            ("bowl1", "bowl2"), key=lambda b: data.body_xpos[self.obj_body_id[b], 2]
        )
        for b in (lower, upper):
            idx = self.obj_body_id[b]
            if (
                not OU.obj_inside_of(self, b, self.cab)
                or not released_and_still(self, b)
                or data.body_xpos[idx, 2] >= data.get_body_xpos("ep_insert")[2]
                or data.body_xmat[idx].reshape(3, 3)[2, 2] < 0.85
            ):
                return False
        return (
            supported_by(self, lower, self.cab.naming_prefix)
            and supported_by(self, upper, self.objects[lower].naming_prefix)
            and OU.check_obj_in_receptacle(self, upper, lower)
        )


class RCPlateSlot(RCDishwasherPrep):
    def _get_obj_cfgs(self):
        dish = super()._get_obj_cfgs()[0]
        dish.update(name="plate", obj_groups="plate", object_scale=0.7)
        return [dish]

    def get_ep_meta(self):
        # LoadDishwasher's instruction expects dish0 and dish1.
        from robocasa.environments.kitchen.kitchen import Kitchen

        meta = Kitchen.get_ep_meta(self)
        meta["lang"] = (
            "Insert the plate upright between the middle pair of tines on the extended upper rack."
        )
        return meta

    def _check_success(self):
        m, d = self.sim.model, self.sim.data
        body = m.jnt_bodyid[m.joint_name2id(self.dishwasher._joint_names["rack"])]
        frame = d.body_xmat[body].reshape(3, 3)
        plate = self.obj_body_id["plate"]
        local = frame.T @ (d.body_xpos[plate] - d.body_xpos[body])
        axis = frame.T @ d.body_xmat[plate].reshape(3, 3)[:, 2]
        return (
            abs(local[0]) < 0.020
            and abs(local[1] + 0.024) < 0.15
            and abs(axis[0]) > 0.85
            and self.dishwasher.check_rack_contact(self, "plate")
            and released_and_still(self, "plate")
        )
