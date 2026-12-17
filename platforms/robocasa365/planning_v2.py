"""Development-only planning conditions and geometric endpoint predicates."""

from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
from robocasa import (
    CloseCabinet,
    NavigateKitchen,
    PickPlaceCabinetToCounter,
    PickPlaceCounterToCabinet,
)
from robocasa.environments.kitchen.kitchen import Kitchen
from robocasa.models import assets_root
from robocasa.utils import env_utils as EU
from scipy.spatial.transform import Rotation

from .ep_probe import base_pose
from .tasks.ep_physics import released_and_still, supported_by

TASKS = ("Route", "DoorOrder", "Storage", "Extract", "Lid")
CAB = "hingecabinet_2_main_group_1"


def condition_settings(entry, seed, kwargs):
    idx = TASKS.index(entry.entry_id.removeprefix("RC-P-"))
    condition = (
        kwargs.pop("planning_condition", None)
        or ("A", "B")[np.random.default_rng([823, idx, seed]).integers(2)]
    )
    if condition not in ("A", "B"):
        raise ValueError(condition)
    return dict(planning_condition=condition, layout_seed=kwargs.pop("layout_seed", seed))


def numbers(x):
    return " ".join(f"{n:.10g}" for n in x)


def box(body, name, pos, half, color, mass=None):
    for visual in (False, True):
        attrs = dict(
            name=name + ("_visual" if visual else ""),
            type="box",
            pos=numbers(pos),
            size=numbers(half),
            group=str(int(visual)),
            rgba=color,
            contype=str(int(not visual)),
            conaffinity=str(int(not visual)),
        )
        if mass is not None:
            attrs["mass"] = "0" if visual else str(mass)
        ET.SubElement(body, "geom", **attrs)


class Conditions:
    def __init__(self, *args, planning_condition="A", layout_seed=0, **kwargs):
        self.condition = planning_condition
        self.layout_seed = layout_seed
        self.shift = np.random.default_rng([6109, layout_seed]).uniform(-1, 1, 4)
        self.ready = False
        super().__init__(*args, **kwargs)

    def reset(self):
        super().reset()
        self.prepare_planning()
        return self._get_observations(force_update=True)

    def settle(self, n=24):
        cmd = np.zeros(self.action_dim)
        cmd[-1] = -1
        cameras = [o for k, o in self._observables.items() if k.endswith("_image")]
        for o in cameras:
            o.set_enabled(False)
        try:
            for _ in range(n):
                self.step(cmd)
        finally:
            for o in cameras:
                o.set_enabled(True)
        self.timestep = 0
        self.done = False
        self.ready = True

    def _reset_internal(self):
        self.ready = False
        super()._reset_internal()


class DevPlanningRoute(Conditions, NavigateKitchen):
    def _setup_kitchen_references(self):
        Kitchen._setup_kitchen_references(self)
        self.target_fixture = self.register_fixture_ref(
            "target_fixture", dict(id="sink_1_right_group_1")
        )
        self.src_fixture = self.register_fixture_ref("src_fixture", dict(id="island_island_group"))
        self.init_robot_base_ref = self.src_fixture
        self.target_pos, self.target_ori = EU.compute_robot_base_placement_pose(
            self, self.target_fixture
        )

    def _load_model(self, *args, **kwargs):
        super()._load_model(*args, **kwargs)
        # A fixed bank of low cabinets spans the doorway on one side of the island.
        y = -1.63 if self.condition == "A" else -5.51
        b = ET.SubElement(
            self.model.worldbody,
            "body",
            name="planning_console",
            pos=numbers([-0.03 + 0.055 * self.shift[0], y + 0.025 * self.shift[1], 0]),
        )
        box(b, "planning_console_panel", [0, 0, 0.39], [0.19, 0.76, 0.39], ".34 .23 .16 1")
        box(b, "planning_console_top", [0, 0, 0.79], [0.21, 0.77, 0.015], ".76 .73 .66 1")

    def prepare_planning(self):
        # Start farther south to balance the two complete routes to the sink.
        init = np.array([-1.23 + 0.065 * self.shift[0], -4.45 + 0.10 * self.shift[1], 0.0])
        EU.set_robot_to_position(self, init)
        self.sim.forward()
        j = "mobilebase0_joint_mobile_yaw"
        self.sim.data.set_joint_qpos(
            j, self.sim.data.get_joint_qpos(j) - base_pose(self)[2] + 0.08 * self.shift[2]
        )
        self.sim.forward()
        self.settle()

    def _check_success(self):
        if not self.ready or not super()._check_success():
            return False
        speed = [
            self.sim.data.get_joint_qvel("mobilebase0_joint_mobile_" + axis)
            for axis in ("forward", "side", "yaw")
        ]
        return bool(np.linalg.norm(speed[:2]) < 0.05 and abs(speed[2]) < 0.10)


class Cabinet(Conditions):
    def _setup_kitchen_references(self):
        Kitchen._setup_kitchen_references(self)
        self.cab = self.register_fixture_ref("cab", dict(id=CAB))
        self.fxtr = self.cab
        self.counter = self.register_fixture_ref("counter", dict(id="counter_2_main_group_1"))
        self.init_robot_base_ref = self.cab

    def _setup_scene(self):
        Kitchen._setup_scene(self)

    def frame(self):
        m, d = self.sim.model, self.sim.data
        idx = m.body_name2id(self.cab.naming_prefix + "main")
        return d.body_xpos[idx].copy(), d.body_xmat[idx].reshape(3, 3).copy()

    def world(self, v):
        p, r = self.frame()
        return p + r @ v

    def local(self, v):
        p, r = self.frame()
        return r.T @ (v - p)

    def door_joints(self):
        return [self.cab.naming_prefix + side + "doorhinge" for side in ("left", "right")]

    def door_angles(self):
        return np.array([self.sim.data.get_joint_qpos(j) for j in self.door_joints()])

    def doors_closed(self):
        d = self.sim.data
        return (
            all(
                abs(d.get_joint_qpos(j)) < 0.035 and abs(d.get_joint_qvel(j)) < 0.06
                for j in self.door_joints()
            )
            and not self.hand_on_doors()
        )

    def hand_on_doors(self):
        m, d = self.sim.model, self.sim.data
        for c in d.contact[: d.ncon]:
            names = [m.geom_id2name(g) or "" for g in (c.geom1, c.geom2)]
            if any(n.startswith(("robot0", "gripper")) for n in names) and any(
                n.startswith(self.cab.naming_prefix) and ("door" in n or "flange" in n)
                for n in names
            ):
                return True
        return False

    def set_doors(self, angles):
        for j, q in zip(self.door_joints(), angles, strict=True):
            self.sim.data.set_joint_qpos(j, q)
        self.sim.forward()

    def place(self, name, local, rotation=None):
        p, r = self.frame()
        q = Rotation.from_matrix(r if rotation is None else r @ rotation).as_quat()
        joint = self.objects[name].joints[0]
        self.sim.data.set_joint_qpos(joint, np.r_[p + r @ local, q[[3, 0, 1, 2]]])
        self.sim.data.set_joint_qvel(joint, np.zeros(6))
        self.sim.forward()

    def pose(self, name):
        return self.sim.data.body_xpos[self.obj_body_id[name]].copy()

    def stance(self):
        base = self.world([0.035 * self.shift[0], -0.91 + 0.018 * self.shift[1], 0])
        EU.set_robot_to_position(self, base)
        self.sim.forward()

    def support_z(self, name):
        g = self.sim.model.geom_name2id(self.cab.naming_prefix + name)
        return self.local(self.sim.data.geom_xpos[g])[2] + self.sim.model.geom_size[g, 2]

    def _get_obj_cfgs(self):
        return []

    def object_cfg(self, name, kind, scale=1.0):
        return dict(
            name=name,
            obj_groups=kind,
            object_scale=scale,
            placement=dict(
                fixture=self.counter,
                sample_region_kwargs=dict(ref=self.cab),
                size=(0.63, 0.32),
                pos=("ref", -1.0),
            ),
        )


class DevPlanningDoorOrder(Cabinet, CloseCabinet):
    def _load_model(self, *args, **kwargs):
        super()._load_model(*args, **kwargs)
        side = "right" if self.condition == "A" else "left"
        body = self.model.worldbody.find(
            f".//body[@name='{self.cab.naming_prefix}hinge{side}door']"
        )
        # Exterior astragal covers the adjoining leaf, just proud of its front face.
        sign = 1 if side == "right" else -1
        box(
            body,
            self.cab.naming_prefix + "flange",
            [-sign * 0.005, -0.209, 0.17],
            [0.014, 0.008, 0.19],
            ".38 .26 .17 1",
            0.10,
        )

        lip = body.find(f"geom[@name='{self.cab.naming_prefix}flange']")
        lip.set("priority", "2")
        lip.set("solref", ".006 1")
        lip.set("solimp", ".98 .999 .001")

    def prepare_planning(self):
        self.stance()
        self.set_doors([-0.70 - 0.09 * self.shift[1], 0.70 + 0.09 * self.shift[2]])
        self.settle()

    def _check_success(self):
        return bool(self.ready and self.doors_closed())


class DevPlanningStorage(Cabinet, PickPlaceCounterToCabinet):
    def _get_obj_cfgs(self):
        return [self.object_cfg("obj", "boxed_food", 0.7)]

    def _load_model(self, *args, **kwargs):
        super()._load_model(*args, **kwargs)
        body = self.model.worldbody.find(f".//body[@name='{self.cab.naming_prefix}main']")
        bottom = body.find(f"geom[@name='{self.cab.naming_prefix}bottom']")
        w = float(bottom.get("size").split()[0]) - 0.03
        box(body, "planning_divider", [0, 0.012, 0], [0.009, 0.165, 0.425], ".46 .35 .26 1")
        # A removable carton in each native shelf bay of the occupied column.
        side = -1 if self.condition == "A" else 1
        for i in range(3):
            name = f"planning_carton_{i}"
            b = ET.SubElement(self.model.worldbody, "body", name=name, pos=numbers([2 * i, 0, -12]))
            ET.SubElement(b, "freejoint", name=name + "_joint")
            box(b, name + "_box", [0, 0, 0], [(w - 0.022) / 2, 0.166, 0.124], ".66 .44 .23 1", 0.65)
        self.carton_x = side * (w + 0.009) / 2

    def prepare_planning(self):
        self.stance()
        self.set_doors([0, 0])
        _, r = self.frame()
        s = self.shift
        quat = np.roll(Rotation.from_matrix(r).as_quat(), 1)
        for i, z in enumerate(
            [
                self.support_z("bottom"),
                self.support_z("level1_shelf"),
                self.support_z("level2_shelf"),
            ]
        ):
            self.sim.data.set_joint_qpos(
                f"planning_carton_{i}_joint",
                np.r_[self.world([self.carton_x + 0.003 * s[0], 0.001 * s[1], z + 0.125]), quat],
            )
            self.sim.data.set_joint_qvel(f"planning_carton_{i}_joint", np.zeros(6))
        self.sim.forward()
        # top_0 is the worktop panel below the cabinet in this kitchen.
        model, data = self.sim.model, self.sim.data
        top_name = self.counter.naming_prefix + "top_0"
        top = model.geom_name2id(top_name)
        center = data.geom_xpos[top]
        axes = data.geom_xmat[top].reshape(3, 3)
        half = model.geom_size[top]
        # Fit the entire box and the full seeded XY displacement on the panel.
        # All placement bounds below are in the panel's own coordinate frame.
        corners = np.asarray(self.objects["obj"].get_bbox_points()) @ r.T @ axes
        jitter = 0.025 * (r.T @ axes)[:2]
        margin = np.abs(jitter[:, :2]).sum(axis=0) + 0.005
        low = -half[:2] - corners[:, :2].min(axis=0) + margin
        high = half[:2] - corners[:, :2].max(axis=0) - margin
        if np.any(low > high):
            raise ValueError(f"Food box does not fit on {top_name}")
        nominal = (self.world([0, -0.43, 0]) - center) @ axes
        xy = np.clip(nominal[:2], low, high) + s[:2] @ jitter[:, :2]
        z = half[2] - corners[:, 2].min() + 0.005
        self.place("obj", self.local(center + axes @ np.r_[xy, z]))
        self.settle()

        # A side contact, a box still falling, or contact with the floor is
        # insufficient. Require a resting contact on this panel's upper face.
        upward_load = self._box_support_load(top)
        weight = model.body_subtreemass[self.obj_body_id["obj"]] * -model.opt.gravity[2]
        if upward_load < 0.5 * weight or not released_and_still(self, "obj"):
            raise ValueError(
                f"Storage Reset: food box did not settle on {top_name} "
                f"(layout_seed={self.layout_seed}, upward_load={upward_load:.4f} N, "
                f"weight={weight:.4f} N, position={self.pose('obj')})"
            )

    def _box_support_load(self, top):
        model, data = self.sim.model, self.sim.data
        top_normal = data.geom_xmat[top].reshape(3, 3)[:, 2]
        box_root = self.obj_body_id["obj"]
        load = 0.0
        wrench = np.empty(6)
        for index, contact in enumerate(data.contact[: data.ncon]):
            a, b = contact.geom1, contact.geom2
            if top not in (a, b):
                continue
            other = b if a == top else a
            if model.body_rootid[model.geom_bodyid[other]] != box_root:
                continue
            # MuJoCo reports the force on geom2 in the contact frame.
            frame = contact.frame.reshape(3, 3)
            sign = 1 if a == top else -1
            height = (contact.pos - data.geom_xpos[top]) @ top_normal
            if sign * frame[0] @ top_normal < 0.9 or abs(height - model.geom_size[top, 2]) > 0.002:
                continue
            mujoco.mj_contactForce(model._model, data._data, index, wrench)
            load += sign * (wrench[:3] @ frame)[2]
        return load

    def half(self, name):
        return np.ptp(self.objects[name].get_bbox_points(), axis=0) / 2

    def _check_success(self):
        if not self.ready:
            return False
        d, m = self.sim.data, self.sim.model
        p, r = self.frame()
        idx = self.obj_body_id["obj"]
        corners = self.objects["obj"].get_bbox_points()
        points = (np.asarray(corners) @ d.body_xmat[idx].reshape(3, 3).T + d.body_xpos[idx] - p) @ r

        def inside(v):
            return bool(
                np.all(np.abs(v[:, 0]) < 0.411)
                and np.all(v[:, 1] > -0.198)
                and np.all(v[:, 1] < 0.198)
                and np.all(np.abs(v[:, 2]) < 0.435)
            )

        shelves = tuple(
            self.cab.naming_prefix + n for n in ("bottom", "level1_shelf", "level2_shelf")
        )
        if not (
            inside(points)
            and self.doors_closed()
            and released_and_still(self, "obj")
            and supported_by(self, "obj", shelves + ("planning_carton_",))
        ):
            return False
        for i in range(3):
            name = f"planning_carton_{i}"
            g = m.geom_name2id(name + "_box")
            signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
            corners = signs * m.geom_size[g]
            if not inside((corners @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g] - p) @ r):
                return False
            if np.linalg.norm(d.get_joint_qvel(name + "_joint")) > 0.20:
                return False
        return True


class DevPlanningExtract(Cabinet, PickPlaceCabinetToCounter):
    def _get_obj_cfgs(self):
        bowl = str(Path(assets_root) / "objects/objaverse/bowl/bowl_18/model.xml")
        cfgs = [
            self.object_cfg("obj", "mug", 0.45),
            self.object_cfg("blue", bowl, 0.65),
            self.object_cfg("amber", bowl, 0.65),
        ]
        for cfg in cfgs:
            cfg["placement"].update(
                ensure_valid_placement=False, ensure_object_boundary_in_range=False
            )
        return cfgs

    def _load_model(self, *args, **kwargs):
        super()._load_model(*args, **kwargs)
        for name, color in [("blue", ".18 .41 .74 1"), ("amber", ".8 .45 .17 1")]:
            body = self.model.worldbody.find(f".//body[@name='{name}_main']")
            # The knob on the outside of an inverted bowl makes a removable food cover.
            z = min(p[2] for p in self.objects[name].get_bbox_points())
            # A forward-facing tab attaches to the crown of the upturned bowl.
            box(body, name + "_stem", [0, 0.043, z - 0.008], [0.011, 0.052, 0.010], color, 0.010)
            box(body, name + "_knob", [0, 0.093, z - 0.018], [0.016, 0.022, 0.022], color, 0.012)

    def prepare_planning(self):
        self.stance()
        self.set_doors([-1.52, 1.52])
        z = self.support_z("bottom")
        s = self.shift
        # Color and bay stay paired. Only the concealed cup switches sides.
        bays = [
            np.array([0.122 + sign * 0.122 + 0.055 * s[0], -0.108 + 0.014 * s[1], z])
            for sign in (-1, 1)
        ]
        self.source = bays[0 if self.condition == "A" else 1].copy()
        self.place(
            "obj",
            self.source + [0, 0, -min(p[2] for p in self.objects["obj"].get_bbox_points()) + 0.001],
        )
        down = Rotation.from_euler("x", 180, degrees=True).as_matrix()
        for bay, name in zip(bays, ("blue", "amber"), strict=True):
            top = max(p[2] for p in self.objects[name].get_bbox_points())
            self.place(name, bay + [0, 0, top + 0.001], down)
        self.settle()

    def still_covered(self, name):
        cover = self.obj_body_id[name]
        rot = self.sim.data.body_xmat[cover].reshape(3, 3)
        delta = rot.T @ (self.pose("obj") - self.pose(name))
        lo, hi = (
            np.min(self.objects[name].get_bbox_points(), axis=0),
            np.max(self.objects[name].get_bbox_points(), axis=0),
        )
        return bool(
            rot[2, 2] < -0.75
            and np.linalg.norm(delta[:2]) < min(hi[:2] - lo[:2]) * 0.44
            and lo[2] - 0.01 < delta[2] < hi[2] + 0.025
        )

    def _check_success(self):
        if not self.ready:
            return False
        return bool(
            released_and_still(self, "obj")
            and supported_by(self, "obj", self.counter.naming_prefix)
            and all(
                not self.still_covered(n)
                and self.pose(n)[2] > 0.85
                and released_and_still(self, n)
                and (
                    supported_by(self, n, self.counter.naming_prefix)
                    or supported_by(self, n, self.cab.naming_prefix)
                )
                for n in ("blue", "amber")
            )
        )
