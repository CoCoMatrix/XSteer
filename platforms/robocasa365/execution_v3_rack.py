"""Small wooden countertop drainer with a source bay and a brass target bay."""

from xml.etree import ElementTree as ET

import mujoco
import numpy as np
from robocasa import PackFruitContainer
from robocasa.environments.kitchen.kitchen import Kitchen
from robocasa.utils.env_utils import set_robot_to_position
from scipy.spatial.transform import Rotation

from .ep_plate import servo
from .execution_v2 import fmt
from .policy_io import RoboCasa365PolicyIO
from .tasks.ep_physics import released_and_still, supported_by


class DevExecutionV3Slot(PackFruitContainer):
    brass_rack = False

    def _setup_kitchen_references(self):
        Kitchen._setup_kitchen_references(self)
        self.counter = self.register_fixture_ref("counter", dict(id="island_island_group_1"))
        self.init_robot_base_ref = self.counter

    def _setup_scene(self):
        Kitchen._setup_scene(self)

    def get_ep_meta(self):
        return Kitchen.get_ep_meta(self)

    def _get_obj_cfgs(self):
        return [
            dict(
                name="plate",
                obj_groups="plate",
                object_scale=0.70,
                placement=dict(fixture=self.counter, size=(0.80, 0.36), pos=(0, -1), rotation=0),
            )
        ]

    def _check_success(self):
        if not getattr(self, "dev_ready", False):
            return False
        d = self.sim.data
        b = self.obj_body_id["plate"]
        frame = d.get_site_xmat("exec_slot")
        local = frame.T @ (d.body_xpos[b] - d.get_site_xpos("exec_slot"))
        normal = frame.T @ d.body_xmat[b].reshape(3, 3)[:, 2]
        bottom = local[2] - self.plate_radius * np.sqrt(max(0.0, 1 - normal[2] ** 2))
        return bool(
            abs(local[0]) < 0.015
            and abs(local[1]) < 0.035
            and abs(normal[0]) > np.cos(np.deg2rad(12))
            and -0.009 < bottom < 0.018
            and self.rack_support()
            and released_and_still(self, "plate")
            and all(len(v) == 2 and max(abs(x) for x in v) < 0.0165 for v in self.guide_sections())
        )

    def guide_sections(self):
        # Trace through the actual plate hull at both pairs of pegs, below their tips.
        m, d = self.sim.model, self.sim.data
        origin = d.get_site_xpos("exec_slot")
        basis = d.get_site_xmat("exec_slot")
        plate = self.obj_body_id["plate"]
        if not hasattr(self, "plate_mesh_ids"):
            self.plate_mesh_ids = [
                g
                for g in range(m.ngeom)
                if m.body_rootid[m.geom_bodyid[g]] == plate
                and m.geom_type[g] == 7
                and m.geom_contype[g]
            ]
        sections = []
        for y in (-0.039, 0.039):
            sides = []
            for sign in (-1, 1):
                start = origin + basis @ [sign * 0.045, y, 0.042]
                distances = [
                    mujoco.mj_rayMesh(m._model, d._data, g, start, -sign * basis[:, 0])
                    for g in self.plate_mesh_ids
                ]
                positive = [x for x in distances if x >= 0]
                if not positive:
                    break
                sides.append(sign * (0.045 - min(positive)))
            sections.append(sides)
        return sections

    def rack_support(self):
        return supported_by(self, "plate", "drainer_rail")

    def prepare(self, a, settings):
        self.dev_ready = False
        self.reset()
        rng = np.random.default_rng([settings["layout_seed"], 984])
        xy = np.array([4.29, -2.46]) + rng.uniform(-0.021, 0.021, 2)
        d = self.sim.data
        plate = self.objects["plate"]
        b = self.obj_body_id["plate"]
        # The native plate placement gives the physical worktop height.
        floor = d.body_xpos[b, 2] + min(p[2] for p in plate.get_bbox_points()) - 0.001
        root = ET.fromstring(self.edit_model_xml(self.model.get_xml()))
        body = ET.SubElement(
            root.find("worldbody"), "body", name="counter_drainer", pos=fmt([*xy, floor])
        )
        if self.brass_rack:
            # One satin-brass finish for both support rails and both pairs of guides.
            ET.SubElement(
                root.find("asset"),
                "material",
                name="drainer_brass",
                rgba=".73 .54 .27 1",
                specular=".58",
                shininess=".48",
            )
        rot = Rotation.from_euler("y", settings["value"], degrees=True)
        for y in (-0.039, 0.039):
            ET.SubElement(
                body,
                "geom",
                name=f"drainer_rail_{y}",
                type="box",
                group="1",
                pos=fmt([0, y, 0.009]),
                size=".16 .009 .009",
                rgba=".49 .31 .16 1",
            )
        for x, r, name, color in (
            (-0.070, rot, "target", ".66 .49 .25 1"),
            (0.085, Rotation.identity(), "source", ".48 .30 .15 1"),
        ):
            for sign in (-1, 1):
                for i, y in enumerate((-0.039, 0.039)):
                    foot = np.array([x + sign * 0.015, y, 0.017])
                    end = foot + r.apply([0, 0, 0.087])
                    ET.SubElement(
                        body,
                        "geom",
                        name=f"drainer_{name}_{sign}_{i}",
                        type="capsule",
                        group="1",
                        fromto=fmt(np.r_[foot, end]),
                        size=".0035",
                        rgba=color,
                    )
        if self.brass_rack:
            for geom in body.findall("geom"):
                del geom.attrib["rgba"]
                geom.set("material", "drainer_brass")
        ET.SubElement(
            body,
            "site",
            name="exec_slot",
            pos="-.070 0 .018",
            quat=fmt(np.roll(rot.as_quat(), 1)),
            size=".001",
            rgba="0 0 0 0",
        )
        init = self.sim.get_state().flatten().copy()
        self.reset_from_xml_string(ET.tostring(root, encoding="unicode"))
        self.sim.set_state_from_flattened(init)
        self.sim.forward()
        d = self.sim.data
        b = self.obj_body_id["plate"]
        frame = RoboCasa365PolicyIO(a).frames()
        stance = np.asarray(self.init_robot_base_pos).copy()
        stance[:2] += np.array([4.25, -1.87]) - frame.base_pos[:2]
        set_robot_to_position(self, stance)
        self.sim.forward()
        self.plate_radius = np.ptp(np.asarray(plate.get_bbox_points())[:, 0]) / 2
        q = np.roll(Rotation.from_euler("y", 90, degrees=True).as_quat(), 1)
        j = self.objects["plate"].joints[0]
        d.set_joint_qpos(j, np.r_[xy + [0.085, 0], floor + 0.025 + self.plate_radius, q])
        d.set_joint_qvel(j, np.zeros(6))
        self.sim.forward()
        cams = [self._observables[c + "_image"] for c in a.capabilities.cameras]
        for c in cams:
            c.set_enabled(False)
        try:
            cmd = np.zeros(self.action_dim)
            cmd[-1] = -1
            for _ in range(32):
                self.step(cmd)
            goal = d.body_xpos[b].copy() + [0, 0, self.plate_radius - 0.017]
            ori = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]])
            for height, grip, n in ((0.13, -1, 65), (0, -1, 65), (0, 1, 20), (0.105, 1, 70)):
                servo(a, goal + [0, 0, height], ori, grip, n)
            if not self._check_grasp(self.robots[0].gripper, self.objects["plate"]):
                raise RuntimeError("The preparation did not produce a physical plate grasp")
            self.timestep = 0
            self.done = False
            self.dev_ready = True
        finally:
            for c in cams:
                c.set_enabled(True)
        self.sim.forward()
        return self._get_observations(force_update=True)


class DevExecutionBrassSlot(DevExecutionV3Slot):
    brass_rack = True
