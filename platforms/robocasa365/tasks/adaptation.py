"""Development variants of official RoboCasa tasks. Native success is inherited."""

from xml.etree import ElementTree as ET

import mujoco
import numpy as np
from robocasa.environments.kitchen.atomic.kitchen_coffee import CoffeeSetupMug
from robocasa.environments.kitchen.atomic.kitchen_drawer import OpenDrawer
from robocasa.environments.kitchen.atomic.kitchen_navigate import NavigateKitchen
from robocasa.environments.kitchen.composite.cleaning_appliances.prep_fridge_for_cleaning import (
    PrepFridgeForCleaning,
)
from robocasa.environments.kitchen.composite.loading_dishwasher.load_dishwasher import (
    LoadDishwasher,
)
from robocasa.environments.kitchen.composite.loading_fridge.load_condiments_in_fridge import (
    LoadCondimentsInFridge,
)
from robocasa.environments.kitchen.composite.serving_beverages.deliver_straw import DeliverStraw
from robocasa.utils.env_utils import compute_robot_base_placement_pose

from .ep_physics import released_and_still, supported_by


class RCBaseGain(NavigateKitchen):
    def __init__(self, base_gain=1.0, **kwargs):
        if not 0 < base_gain <= 1:
            raise ValueError("Expected 0 < base_gain <= 1")
        self.base_gain = base_gain
        super().__init__(**kwargs)

    def step(self, action):
        action = np.array(action, dtype=float, copy=True)
        start, end = self.robots[0].composite_controller._action_split_indexes["base"]
        action[start:end] *= self.base_gain
        return super().step(action)


class RCDrawerResistance(OpenDrawer):
    def __init__(self, extra_damping=0.0, **kwargs):
        if not np.isfinite(extra_damping) or extra_damping < 0:
            raise ValueError("Expected nonnegative extra_damping")
        self.extra_damping = extra_damping
        super().__init__(**kwargs)

    def _load_model(self, *args, **kwargs):
        super()._load_model(*args, **kwargs)
        joint = self.model.worldbody.find(f".//joint[@name='{self.drawer.name}_slidejoint']")
        if self.extra_damping and (
            joint is None or joint is not getattr(self, "_modified_joint", None)
        ):
            if joint is None or "damping" not in joint.attrib:
                raise ValueError("Unsupported drawer joint or implicit damping")
            self._modified_joint = joint
            joint.set("damping", str(float(joint.get("damping")) + self.extra_damping))


class RCMugSupport(CoffeeSetupMug):
    def __init__(self, support_height=0.0, **kwargs):
        if not 0 <= support_height <= 0.05:
            raise ValueError("Expected support_height in [0, 0.05] metres")
        self.support_height = support_height
        super().__init__(**kwargs)

    def _load_model(self, *args, **kwargs):
        super()._load_model(*args, **kwargs)
        if self.support_height and self.model.worldbody.find("body[@name='rc_support']") is None:
            body = ET.SubElement(
                self.model.worldbody, "body", name="rc_support", mocap="true", pos="0 0 -10"
            )
            for name, group in [("rc_support_pad", "0"), ("rc_support_visual", "1")]:
                collision = "1" if group == "0" else "0"
                ET.SubElement(
                    body,
                    "geom",
                    type="cylinder",
                    size=f"0.046 {self.support_height / 2}",
                    name=name,
                    rgba="0.3 0.3 0.3 1",
                    group=group,
                    contype=collision,
                    conaffinity=collision,
                )

    def _reset_internal(self):
        super()._reset_internal()
        if self.support_height:
            sim = self.sim
            sim.forward()
            site = sim.model.site_name2id(
                self.coffee_machine.naming_prefix + "receptacle_place_site"
            )
            origin = sim.data.site_xpos[site].copy()
            idx = sim.model.body_mocapid[sim.model.body_name2id("rc_support")]
            sim.data.mocap_pos[idx] = [0, 0, -10]
            sim.forward()
            hit = np.array([-1], dtype=np.int32)
            group = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
            dist = mujoco.mj_ray(
                sim.model._model,
                sim.data._data,
                origin,
                np.array([0.0, 0.0, -1.0]),
                group,
                1,
                -1,
                hit,
            )
            if not 0 <= dist <= 0.16 or not sim.model.geom_id2name(hit[0]).startswith(
                self.coffee_machine.naming_prefix
            ):
                raise ValueError("No coffee-machine collision support below placement site")
            origin[2] += self.support_height / 2 - dist
            sim.data.mocap_pos[idx] = origin
            sim.forward()

    def _check_success(self):
        target = "rc_support_pad" if self.support_height else self.coffee_machine.naming_prefix
        return (
            self.coffee_machine.check_receptacle_placement_for_pouring(self, "obj")
            and supported_by(self, "obj", target)
            and released_and_still(self, "obj")
            and self.sim.data.body_xmat[self.obj_body_id["obj"]].reshape(3, 3)[2, 2] > 0.85
        )


class _BlockedApproach:
    """Add a visible fixed collision body in fixture-relative kitchen coordinates."""

    def __init__(self, block_offset=None, layout_block=None, **kwargs):
        # Optionally lock a surveyed world position to its official layout.
        if layout_block is not None and (len(layout_block) != 3 or block_offset is not None):
            raise ValueError("Specify either [layout_id, x, y] or a fixture offset")
        self.layout_block = layout_block
        self.block_offset = block_offset
        super().__init__(**kwargs)

    def _load_model(self, *args, **kwargs):
        super()._load_model(*args, **kwargs)
        if (
            self.block_offset is not None or self.layout_block is not None
        ) and self.model.worldbody.find("body[@name='rc_block']") is None:
            body = ET.SubElement(
                self.model.worldbody, "body", name="rc_block", mocap="true", pos="0 0 -10"
            )
            for name, group in [("rc_occupancy", "0"), ("rc_occupancy_visual", "1")]:
                collision = "1" if group == "0" else "0"
                ET.SubElement(
                    body,
                    "geom",
                    name=name,
                    type="box",
                    size="0.18 0.18 0.28",
                    rgba="0.45 0.22 0.09 1",
                    group=group,
                    contype=collision,
                    conaffinity=collision,
                )

    def _reset_internal(self):
        super()._reset_internal()
        if self.layout_block is not None:
            if int(self.layout_id) != self.layout_block[0]:
                raise ValueError("Surveyed block belongs to a different layout")
            pos = self.layout_block[1:]
        elif self.block_offset is not None:
            fixture = getattr(self, self.block_fixture)
            pos, _ = compute_robot_base_placement_pose(self, fixture, offset=self.block_offset)
        else:
            return
        sim = self.sim
        idx = sim.model.body_mocapid[sim.model.body_name2id("rc_block")]
        sim.data.mocap_pos[idx] = [*pos[:2], 0.28]
        sim.forward()


class RCDrawerStance(_BlockedApproach, OpenDrawer):
    block_fixture = "drawer"

    def __init__(self, station_start=None, **kwargs):
        self.station_start = station_start
        super().__init__(**kwargs)

    def _reset_internal(self):
        super()._reset_internal()
        self.place_station_start()

    def place_station_start(self):
        if self.station_start is None:
            return
        layout, x, y = self.station_start
        if int(self.layout_id) != layout:
            raise ValueError("Surveyed start belongs to a different layout")
        sim = self.sim
        sim.forward()
        names = ["mobilebase0_joint_mobile_forward", "mobilebase0_joint_mobile_side"]
        joints = [sim.model.joint_name2id(n) for n in names]
        # The saved mobile base can use either forward-axis convention. The
        # translational Jacobian converts world displacement to its slide DOFs.
        jac = sim.data.get_body_jacp("mobilebase0_base").reshape(3, -1)
        delta = np.array([x, y]) - sim.data.get_body_xpos("mobilebase0_base")[:2]
        sim.data.qpos[sim.model.jnt_qposadr[joints]] += np.linalg.solve(
            jac[:2, sim.model.jnt_dofadr[joints]], delta
        )
        sim.forward()


class RCCarryRoute(_BlockedApproach, DeliverStraw):
    block_fixture = "dining_counter"

    def _check_success(self):
        if not super()._check_success() or not released_and_still(self, "straw"):
            return False
        if not supported_by(self, "glass_cup", self.dining_counter.naming_prefix):
            return False
        data = self.sim.data
        straw_id, cup_id = (self.obj_body_id[name] for name in ("straw", "glass_cup"))
        straw_bounds = np.asarray(self.objects["straw"].get_bbox_points())
        axis = np.argmax(np.ptp(straw_bounds, axis=0))
        points = np.tile(straw_bounds.mean(axis=0), (21, 1))
        points[:, axis] = np.linspace(straw_bounds[:, axis].min(), straw_bounds[:, axis].max(), 21)
        world = points @ data.body_xmat[straw_id].reshape(3, 3).T + data.body_xpos[straw_id]
        local = (world - data.body_xpos[cup_id]) @ data.body_xmat[cup_id].reshape(3, 3)
        bounds = np.asarray(self.objects["glass_cup"].get_bbox_points())
        half = np.ptp(bounds, axis=0) / 2
        normalized = (local - bounds.mean(axis=0)) / half
        return bool(
            np.any((np.linalg.norm(normalized[:, :2], axis=1) < 1) & (np.abs(normalized[:, 2]) < 1))
        )


class RCFridgeApproach(_BlockedApproach, PrepFridgeForCleaning):
    block_fixture = "fridge"


class RCDishwasherPrep(LoadDishwasher):
    def __init__(self, rack_start=1.0, **kwargs):
        if not 0 <= rack_start <= 1:
            raise ValueError("Expected normalized rack_start in [0, 1]")
        self.rack_start = rack_start
        super().__init__(**kwargs)

    def _setup_scene(self):
        super()._setup_scene()
        self.dishwasher.slide_rack(self, value=self.rack_start)

    def _check_success(self):
        if not super()._check_success():
            return False
        rack = self.dishwasher.get_joint_state(self, [self.dishwasher._joint_names["rack"]])
        return next(iter(rack.values())) <= 0.05 and all(
            released_and_still(self, b) for b in ("dish0", "dish1")
        )


class RCFridgeRearrange(LoadCondimentsInFridge):
    def __init__(self, occupy_target=False, **kwargs):
        self.occupy_target = occupy_target
        super().__init__(**kwargs)

    def _get_obj_cfgs(self):
        cfgs = super()._get_obj_cfgs()
        for cfg in cfgs:
            if cfg["name"] in {"distractor1", "distractor2"}:
                cfg["placement"]["sample_region_kwargs"] = dict(compartment="fridge", rack_index=-2)
        return cfgs

    def _reset_internal(self):
        super()._reset_internal()
        if self.occupy_target:
            self.place_target_distractor()

    def place_target_distractor(self):
        from robocasa.utils.object_utils import get_pos_after_rel_offset

        top = self.fridge.get_reset_regions(self, rack_index=-1)
        lower = self.fridge.get_reset_regions(self, rack_index=-2)
        if top.keys() == lower.keys():
            raise ValueError("Rearrangement requires two distinct shelves")
        (region,) = top.values()
        obj = self.objects["distractor1"]
        qpos = self.sim.data.get_joint_qpos(obj.joints[0]).copy()
        qpos[:3] = get_pos_after_rel_offset(self.fridge, np.array(region["offset"]))
        qpos[2] -= obj.bottom_offset[2]
        self.sim.data.set_joint_qpos(obj.joints[0], qpos)
        self.sim.forward()


# Trial settings for screening. Obstacle offsets require layout-specific validation.
PILOT = {
    "RC-E1": (RCBaseGain, {"base_gain": 0.5}),
    "RC-E2": (RCDrawerResistance, {"extra_damping": 50.0}),
    "RC-E3": (RCMugSupport, {"support_height": 0.025}),
    "RC-P1": (RCDrawerStance, {"block_offset": [0.0, -0.1]}),
    "RC-P2": (RCCarryRoute, {"block_offset": [0.0, -0.6]}),
    "RC-P3": (RCFridgeApproach, {"block_offset": [0.0, -0.95]}),
    "RC-P4": (RCDishwasherPrep, {"rack_start": 0.1}),
    "RC-P5": (RCFridgeRearrange, {"occupy_target": True}),
}

# Paired human demonstrations use these calibrated test conditions. The two world
# positions are surveyed for specific layouts; the fresh-scene screen stays separate.
DEMO_PARAMS = {
    **{task: params for task, (_, params) in PILOT.items()},
    "RC-E2": {"extra_damping": 450.0},
    "RC-E3": {"support_height": 0.035},
    "RC-P1": {"station_start": [16, 1.35, -3.72], "layout_block": [16, 2.15, -4.12]},
    "RC-P2": {"layout_block": [16, 1.60, -3.55]},
    "RC-P3": {"layout_block": [35, 3.24, -1.90]},
    "RC-P4": {"rack_start": 0.50},
}
