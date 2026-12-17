"""Countertop pantry shelf, with the same three food cartons in both conditions."""

from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from robocasa import PackFruitContainer
from robocasa.environments.kitchen.kitchen import Kitchen
from robocasa.utils.env_utils import set_robot_to_position

from .ep_probe import base_pose
from .planning_v2 import Conditions, numbers
from .tasks.ep_physics import released_and_still, supported_by


class DevPlanningShelfExtract(Conditions, PackFruitContainer):
    cartons = ("rice", "oats", "flour")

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
                name=n,
                obj_groups="boxed_food",
                object_scale=0.45,
                placement=dict(fixture=self.counter, size=(0.72, 0.35), pos=(0, -1)),
            )
            for n in self.cartons
        ]

    def _load_model(self, *args, **kwargs):
        super()._load_model(*args, **kwargs)
        self.origin = np.array([4.25 + 0.025 * self.shift[0], -2.44 + 0.015 * self.shift[1], 0.919])
        shelf = ET.SubElement(
            self.model.worldbody, "body", name="pantry_shelf", pos=numbers(self.origin)
        )

        def wood(name, pos, size):
            ET.SubElement(
                shelf,
                "geom",
                type="box",
                name="pantry_" + name,
                group="1",
                pos=numbers(pos),
                size=numbers(size),
                rgba=".60 .42 .25 1",
            )

        wood("base", [0, 0, 0.082], [0.166, 0.084, 0.006])
        for i, x in enumerate((-0.151, 0.151)):
            wood(f"foot{i}", [x, 0, 0.038], [0.008, 0.078, 0.038])
        for name, color in zip(
            self.cartons, (".17 .39 .25 1", ".77 .49 .25 1", ".93 .87 .73 1"), strict=True
        ):
            body = self.model.worldbody.find(f".//body[@name='{name}_main']")
            for child in list(body):
                if child.tag in ("body", "geom", "inertial"):
                    body.remove(child)
            ET.SubElement(
                body, "inertial", pos="0 0 0", mass=".064", diaginertia=".0000406 .0000384 .0000267"
            )
            mat = "shelf_label_" + name
            ET.SubElement(
                self.model.asset,
                "texture",
                name=mat,
                type="2d",
                file=str(Path(__file__).parent / "planning_v3_assets" / (name + ".png")),
            )
            ET.SubElement(self.model.asset, "material", name=mat, texture=mat)
            ET.SubElement(
                body,
                "geom",
                name=name + "_carton",
                type="box",
                size=".024 .026 .035",
                group="1",
                rgba=color,
                mass=".064",
                friction=".8 .003 .0001",
            )
            # Explicit UVs keep the printed label legible on a thin cardboard sleeve.
            vertices = [
                (x, y, z)
                for y in (-0.0001, 0.0001)
                for x, z in ((-0.023, -0.031), (0.023, -0.031), (0.023, 0.031), (-0.023, 0.031))
            ]
            ET.SubElement(
                self.model.asset,
                "mesh",
                name=mat + "_print",
                vertex=numbers(np.ravel(vertices)),
                texcoord="0 1 1 1 1 0 0 0 " * 2,
                face="0 1 2 0 2 3 6 5 4 7 6 4 0 4 5 0 5 1 2 6 7 2 7 3 1 5 6 1 6 2 3 7 4 3 4 0",
            )
            for side, (pos, quat) in enumerate(
                (
                    ("0 .0262 0", "0 0 0 1"),
                    ("-.0242 0 0", ".70710678 0 0 -.70710678"),
                    (".0242 0 0", ".70710678 0 0 .70710678"),
                )
            ):
                ET.SubElement(
                    body,
                    "geom",
                    name=f"{name}_print_{side}",
                    type="mesh",
                    mesh=mat + "_print",
                    pos=pos,
                    quat=quat,
                    material=mat,
                    group="1",
                    mass="0",
                    contype="0",
                    conaffinity="0",
                )

    def prepare_planning(self):
        stance = np.asarray(self.init_robot_base_pos).copy()
        stance[:2] += np.array([4.25 + 0.015 * self.shift[2], -1.865]) - base_pose(self)[:2]
        set_robot_to_position(self, stance)
        target_x = -0.078 if self.condition == "A" else 0.078
        for name, x in [("rice", target_x), ("oats", -0.078), ("flour", 0.078)]:
            j = self.objects[name].joints[0]
            stacked = name != "rice" and x == target_x
            z = 0.088 + 0.035 + 0.001 + (0.0705 if stacked else 0)
            self.sim.data.set_joint_qpos(j, np.r_[self.origin + [x, 0, z], 1, 0, 0, 0])
            self.sim.data.set_joint_qvel(j, np.zeros(6))
        self.sim.forward()
        self.settle()
        self.sim.forward()

    def _check_success(self):
        if not self.ready or not supported_by(self, "rice", self.counter.naming_prefix):
            return False
        grounded = {
            n
            for n in self.cartons
            if supported_by(self, n, (self.counter.naming_prefix, "pantry_base"))
        }
        for _ in self.cartons:
            grounded.update(
                n for n in self.cartons if supported_by(self, n, tuple(m + "_" for m in grounded))
            )
        return all(n in grounded and released_and_still(self, n) for n in self.cartons)
