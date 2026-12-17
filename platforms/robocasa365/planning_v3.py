"""Physical conditions for the independent planning V3 review suite."""

from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from robocasa import PickPlaceCabinetToCounter
from robocasa.models import assets_root
from robocasa.utils import env_utils as EU

from .ep_probe import base_pose
from .planning_v2 import (
    Cabinet,
    DevPlanningDoorOrder,
    DevPlanningRoute,
    DevPlanningStorage,
    numbers,
)
from .planning_v2_lid import DevPlanningLid
from .tasks.ep_physics import released_and_still, supported_by


class DevPlanningV3Route(DevPlanningRoute):
    goal_radius_m = 0.50

    def _check_success(self):
        if not self.ready:
            return False
        x, y, yaw = base_pose(self)
        velocity = [
            self.sim.data.get_joint_qvel("mobilebase0_joint_mobile_" + axis)
            for axis in ("forward", "side", "yaw")
        ]
        return bool(
            np.linalg.norm(self.target_pos[:2] - [x, y]) <= self.goal_radius_m
            and np.cos(self.target_ori[2] - yaw) >= 0.98
            and np.linalg.norm(velocity[:2]) < 0.05
            and abs(velocity[2]) < 0.10
        )

    def _load_model(self, *args, **kwargs):
        super()._load_model(*args, **kwargs)
        world = self.model.worldbody
        world.remove(world.find("body[@name='planning_console']"))
        source = Path(assets_root) / "objects/lightwheel/stool/Stool010"
        furniture = ET.parse(source / "model.xml")
        for asset in furniture.find("asset"):
            if asset.get("file"):
                asset.set("file", str(source / asset.get("file")))
            asset.set("name", "v3_" + asset.get("name"))
            if asset.get("texture"):
                asset.set("texture", "v3_" + asset.get("texture"))
            self.model.asset.append(asset)
        lane = -5.51 if self.condition == "A" else -1.63
        for i, offset in enumerate((-0.49, 0, 0.49)):
            body = ET.SubElement(
                world,
                "body",
                name=f"planning_stool_{i}",
                pos=numbers(
                    [0.48 + 0.04 * self.shift[0], lane + offset + 0.02 * self.shift[1], 0.40745]
                ),
            )
            for j, geom in enumerate(furniture.findall(".//body[@name='object']/geom[@mesh]")):
                attrs = dict(geom.attrib)
                visual = attrs.pop("class") == "visual"
                attrs.update(
                    name=f"planning_stool_{i}_{j}",
                    mesh="v3_" + attrs["mesh"],
                    group=str(int(visual)),
                    contype=str(int(not visual)),
                    conaffinity=str(int(not visual)),
                )
                if visual:
                    attrs["material"] = "v3_" + attrs["material"]
                ET.SubElement(body, "geom", **attrs)

    def prepare_planning(self):
        xy = [-1.38 + 0.06 * self.shift[0], -4.25 + 0.10 * self.shift[1]]
        EU.set_robot_to_position(self, np.r_[xy, 0.0])
        self.sim.forward()
        pose = base_pose(self)
        heading = np.arctan2(*(self.target_pos[:2] - pose[:2])[::-1])
        j = "mobilebase0_joint_mobile_yaw"
        self.sim.data.set_joint_qpos(
            j, self.sim.data.get_joint_qpos(j) - pose[2] + heading + 0.035 * self.shift[2]
        )
        self.sim.forward()
        self.settle()


class DevPlanningV3DoorOrder(DevPlanningDoorOrder):
    def _load_model(self, *args, **kwargs):
        super()._load_model(*args, **kwargs)
        prefix = self.cab.naming_prefix
        side = "right" if self.condition == "A" else "left"
        body = self.model.worldbody.find(f".//body[@name='{prefix}hinge{side}door']")
        lip = body.find(f"geom[@name='{prefix}flange_visual']")
        panel = next(g for g in body.iter("geom") if g.get("material") and g is not lip)
        # Six-point section of a rebated stile with two chamfered front corners.
        # The lower end stops above the handle sweep on the opposite leaf.
        section = [
            (-0.014, 0.008),
            (0.014, 0.008),
            (0.014, -0.004),
            (0.010, -0.008),
            (-0.010, -0.008),
            (-0.014, -0.004),
        ]
        vertices = [v for z in (-0.245, 0.245) for x, y in section for v in (x, y, z)]
        mesh = prefix + "astragal_profile"
        ET.SubElement(self.model.asset, "mesh", name=mesh, vertex=numbers(vertices))
        for geom in (lip, body.find(f"geom[@name='{prefix}flange']")):
            xyz = geom.get("pos").split()
            xyz[2] = ".115"
            geom.set("pos", " ".join(xyz))
            geom.set("type", "mesh")
            geom.set("mesh", mesh)
            geom.attrib.pop("size", None)
        lip.set("material", panel.get("material"))
        lip.attrib.pop("rgba", None)


class DevPlanningV3Storage(DevPlanningStorage):
    def _load_model(self, *args, **kwargs):
        super()._load_model(*args, **kwargs)
        for i, food in enumerate(("oats", "rice", "flour")):
            asset = self.model.asset
            name = "v3_pack_" + food
            ET.SubElement(
                asset,
                "texture",
                type="2d",
                name=name,
                file=str(Path(__file__).parent / "planning_v3_assets" / (food + ".png")),
            )
            ET.SubElement(asset, "material", name=name, texture=name, specular=".05")
            geom = self.model.worldbody.find(f".//geom[@name='planning_carton_{i}_box_visual']")
            # Printed sleeve follows the front face of the solid cardboard case.
            w, depth, h = map(float, geom.get("size").split())
            v = [
                (x, y, z)
                for y in (-0.0001, 0.0001)
                for x, z in ((-w, -h), (w, -h), (w, h), (-w, h))
            ]
            triangles = "0 1 2 0 2 3 6 5 4 7 6 4 0 4 5 0 5 1 2 6 7 2 7 3 1 5 6 1 6 2 3 7 4 3 4 0"
            ET.SubElement(
                asset,
                "mesh",
                name=name + "_wrap",
                vertex=numbers(np.ravel(v)),
                texcoord="0 1 1 1 1 0 0 0 " * 2,
                face=triangles,
            )
            b = self.model.worldbody.find(f".//body[@name='planning_carton_{i}']")
            ET.SubElement(
                b,
                "geom",
                name=f"planning_carton_{i}_print",
                type="mesh",
                mesh=name + "_wrap",
                material=name,
                pos=numbers([0, -depth - 0.00012, 0]),
                group="1",
                mass="0",
                contype="0",
                conaffinity="0",
            )


class DevPlanningV3Extract(Cabinet, PickPlaceCabinetToCounter):
    def _get_obj_cfgs(self):
        cfgs = [
            self.object_cfg(n, k, s)
            for n, k, s in (
                ("obj", "mug", 0.60),
                ("front_cup", "mug", 0.60),
                ("front_box", "boxed_food", 0.55),
            )
        ]
        for cfg in cfgs:
            cfg["placement"].update(
                ensure_valid_placement=False, ensure_object_boundary_in_range=False
            )
        return cfgs

    def prepare_planning(self):
        self.stance()
        self.set_doors([-1.52, 1.52])
        z = self.support_z("bottom")
        x = -0.04 + self.shift[0] * 0.026
        for n, dx, y in (
            ("front_cup", 0, -0.116),
            ("front_box", 0.19, -0.116),
            ("obj", 0 if self.condition == "A" else 0.19, -0.058),
        ):
            low = min(p[2] for p in self.objects[n].get_bbox_points())
            self.place(n, [x + dx, y + 0.01 * self.shift[1], z - low + 0.002])
        self.settle()

    def _check_success(self):
        return bool(
            self.ready
            and supported_by(self, "obj", self.counter.naming_prefix)
            and all(released_and_still(self, n) for n in self.objects)
            and all(
                supported_by(self, n, (self.counter.naming_prefix, self.cab.naming_prefix))
                for n in ("front_box", "front_cup")
            )
        )


class DevPlanningV3Lid(DevPlanningLid):
    def edit_model_xml(self, xml):
        root = ET.fromstring(super().edit_model_xml(xml))
        for name in ("tupperware", "lid"):
            body = root.find(f".//body[@name='{name}_main']")
            for g in body.iter("geom"):
                if g.get("group") == "1" or g.get("material"):
                    g.attrib.pop("material", None)
                    g.set("rgba", ".80 .76 .65 1" if name == "tupperware" else ".60 .43 .25 1")
            if name == "tupperware":
                foot = body.find("geom[@name='tupperware_foot']")
                foot.set("mass", ".85")
                for rim in body.findall("geom"):
                    key = rim.get("name", "")
                    if key.startswith(("tupperware_flange", "tupperware_sill", "tupperware_side")):
                        rim.set("priority", "1")
                        rim.set("friction", ".12 .002 .0001")
                    if key.startswith("tupperware_flange"):
                        xyz = rim.get("pos").split()
                        xyz[2] = ".061"
                        rim.set("pos", " ".join(xyz))
            if name == "lid":
                pull = body.find("geom[@name='lid_pull']")
                pull.set("size", ".014 .009 .019")
                pull.set("mass", ".019")
                for sign in (-1, 1):
                    end = ET.SubElement(body, "geom", **dict(pull.attrib))
                    end.set("name", "lid_pull_end" + str(sign))
                    end.set("mass", ".003")
                    end.set("type", "cylinder")
                    end.set("size", ".009 .019")
                    end.set("pos", numbers([sign * 0.014, 0, 0.024]))
                    end.set("rgba", ".36 .25 .14 1")
                pull.set("rgba", ".36 .25 .14 1")
        return ET.tostring(root, encoding="unicode")
