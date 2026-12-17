"""Selection tasks extending the official tabletop pick-and-place families."""

from copy import deepcopy

import numpy as np
from robocasa.environments.tabletop.tabletop import Tabletop
from robocasa.environments.tabletop.tabletop_pnp import TabletopPnP
from robocasa.utils import object_utils as OU

from .catalog import specification
from .common import InstructionMixin, has_upward_contact, pose

MARKER_X = (-0.035, 0.075)
MARKER_RADIUS = 0.008


class SelectionMixin(InstructionMixin):
    def __init__(self, *args, variant="A", **kwargs):
        if variant not in ("A", "B"):
            raise ValueError("variant must be A or B")
        self.variant = variant
        self.spec = specification(type(self).__name__)
        self._identical_info = {}
        # Use native TabletopPnP setup; the generated 24dc mother hardcodes its
        # registry and categories, so explicitly expose aigen for Semantic only.
        TabletopPnP.__init__(
            self,
            *args,
            source_container=self.spec["source"],
            target_container=self.spec["destination"],
            obj_groups=self.spec["category"],
            distractor_config=None,
            use_distractors=False,
            obj_registries=["objaverse", "aigen"]
            if self.spec["split"] == "semantic"
            else ["objaverse"],
            **kwargs,
        )

    def _get_distractor_obj_cfgs(self):
        return []

    def _create_objects(self):
        self._identical_info = {}
        Tabletop._create_objects(self)

    def _create_obj(self, cfg):
        category = cfg["obj_groups"]
        if category in self._identical_info:
            cfg["info"] = deepcopy(self._identical_info[category])
        registries = self.obj_registries
        split = self.obj_instance_split
        if self.spec["mode"] == "semantic" and category == self.spec["category"]:
            self.obj_registries = ["aigen"]
            self.obj_instance_split = None
        else:
            self.obj_registries = ["objaverse", "sketchfab", "lightwheel"]
        try:
            model, info = super()._create_obj(cfg)
        finally:
            self.obj_registries = registries
            self.obj_instance_split = split
        self._identical_info.setdefault(category, deepcopy(info))
        return model, info

    def _get_obj_cfgs(self):
        s = self.spec

        def config(name, cat, xy, scale=1.0):
            return dict(
                name=name,
                obj_groups=cat,
                object_scale=scale,
                placement=dict(
                    fixture=self.counter,
                    size=(0.01, 0.01),
                    pos=xy,
                    rotation=0,
                    ensure_object_boundary_in_range=False,
                    ensure_valid_placement=True,
                ),
            )

        cfgs = [
            config("source", s["source"], (-0.5, 0.15), 1.0),
            config("container", s["destination"], (0.5, 0.15), 1.1),
        ]
        if s["mode"] == "middle":
            cfgs[1] = config("container", s["destination"], (0.40, 0.50), 0.75)
        if s["mode"] == "bowls":
            cfgs[0]["placement"]["pos"] = (0, -0.5)
            cfgs[1]["placement"]["pos"] = (-0.5, 0.3)
            cfgs.append(config("container_other", s["destination"], (0.5, 0.3), 1.1))
        for i in range(s["count"]):
            cat = "apple" if s["mode"] == "semantic" and i == 1 else s["category"]
            cfg = config("obj" if i == 0 else f"obj_{i}", cat, (0, 0), 0.65)
            cfg["placement"] = dict(
                size=(0.001, 0.001),
                rotation=0,
                ensure_object_boundary_in_range=False,
                ensure_valid_placement=True,
                sample_args={"reference": "source"},
            )
            if s["category"] == "banana":
                cfg["placement"]["rotation"] = np.pi / 2
            cfgs.append(cfg)
        return cfgs

    def _load_model(self):
        super()._load_model()
        if self.spec["mode"] == "region":
            # Two familiar small cup-shaped markers, fixed to the destination
            # plate body. Native collision cylinders; no semantic color label.
            import xml.etree.ElementTree as ET

            body = next(
                b
                for b in self.model.worldbody.iter("body")
                if b.get("name") == self.objects["container"].root_body
            )
            # The native loader can re-enter this method after sampling fails.
            if body.find("geom[@name='xsteer_marker_0']") is not None:
                return
            z = float(self.objects["container"].top_offset[2]) + 0.012
            for i, x in enumerate(MARKER_X):
                ET.SubElement(
                    body,
                    "geom",
                    name=f"xsteer_marker_{i}",
                    type="cylinder",
                    pos=f"{x} 0 {z}",
                    size=f"{MARKER_RADIUS} .012",
                    rgba=".65 .65 .65 1",
                    contype="1",
                    conaffinity="1",
                    group="1",
                )

    def _get_placement_initializer(self, cfg_list, **kwargs):
        sampler = super()._get_placement_initializer(cfg_list, **kwargs)
        count = self.spec["count"]
        mode = self.spec["mode"]
        offsets = [(0, 0)]
        if count == 2:
            offsets = [(-0.075, 0), (0.075, 0)] if mode != "depth" else [(0, -0.07), (0, 0.07)]
        elif count == 3:
            offsets = [(-0.10, 0), (0, 0), (0.10, 0)]
        for i, (x, y) in enumerate(offsets):
            name = "obj" if i == 0 else f"obj_{i}"
            if name + "_Sampler" in sampler.samplers:
                part = sampler.samplers[name + "_Sampler"]
                part.x_range = x + np.array([-0.01, 0.01])
                part.y_range = y + np.array([-0.01, 0.01])
                part.z_offset = 0.003
        return sampler

    def _reset_internal(self):
        super()._reset_internal()
        s = self.spec
        self.selected = (
            ("obj" if self.variant == "A" else "obj_1")
            if s["mode"] in ("semantic", "lr", "depth")
            else ("obj_1" if self.variant == "A" else "obj")
            if s["mode"] == "middle"
            else "obj"
        )
        self.goal = (
            ("container" if self.variant == "A" else "container_other")
            if s["mode"] == "bowls"
            else "container"
        )
        self.capture_reset_region()

    def capture_reset_region(self):
        if self.spec["mode"] != "region":
            return
        # Freeze the camera's horizontal axes and the settled landmarks before
        # any policy steps. Plate tilt or subsequent motion cannot rotate the region.
        data = self.sim.data
        right = data.get_camera_xmat("egoview")[:2, 0]
        right = right / np.linalg.norm(right)
        self.region_axes = np.array([right, [-right[1], right[0]]])
        self.region_origin = pose(self, "container")[:2]
        markers = np.array(
            [data.get_geom_xpos(f"xsteer_marker_{i}")[:2] for i in range(len(MARKER_X))]
        )
        self.marker_x = np.sort((markers - self.region_origin) @ right)

    def reset_issues(self):
        issues = []
        for name, obj in self.objects.items():
            support = self.objects["source"] if name.startswith("obj") else self.counter
            if not has_upward_contact(self, obj, support):
                issues.append(f"{name} has no support from {support.name}")
        mode = self.spec["mode"]
        if mode in ("lr", "middle", "depth", "bowls"):
            names = (
                ("container", "container_other")
                if mode == "bowls"
                else ["obj", *(f"obj_{i}" for i in range(1, self.spec["count"]))]
            )
            data = self.sim.data
            camera = data.get_camera_xmat("egoview")
            origin = data.get_camera_xpos("egoview")
            points = np.array([pose(self, name)[:3] - origin for name in names]) @ camera
            depth = -points[:, 2]
            coordinate = depth if mode == "depth" else points[:, 0] / depth
            if np.any(depth <= 0) or np.any(np.diff(coordinate) <= 0):
                issues.append("reset objects do not match the instructed spatial order")
        if mode == "region" and np.diff(self.marker_x)[0] < 0.075:
            issues.append("plate markers have less than 7.5 cm of lateral separation")
        return issues

    @property
    def reset_visible_objects(self):
        return self.objects.keys()

    def _native_placement(self, obj, goal):
        # Tabletop24DC's native placement test, with its object and container
        # names rebound. These scenes have fixed, nontiered receptacles and
        # no objects from the native distractor generator.
        return (
            OU.any_gripper_obj_far(self, obj)
            and OU.any_gripper_obj_far(self, goal)
            and OU.check_obj_in_receptacle(self, obj, goal, spawn_regions=[None])
            and not OU.check_obj_fixture_contact(self, obj, self.counter)
            and OU.check_obj_upright(self, goal, threshold=0.8)
        )

    def _check_success(self):
        if not hasattr(self, "selected"):
            return False
        obj, goal = self.selected, self.goal
        if not self._native_placement(obj, goal):
            return False
        mode = self.spec["mode"]
        if mode == "bowls":
            other = "container_other" if goal == "container" else "container"
            return not self._native_placement(obj, other)
        if mode == "region":
            if not hasattr(self, "marker_x"):
                return False
            x, y = self.region_axes @ (pose(self, obj)[:2] - self.region_origin)
            left, right = self.marker_x
            if self.variant == "A":
                in_region = left + MARKER_RADIUS <= x <= right - MARKER_RADIUS
            else:
                in_region = -0.125 <= x <= left - MARKER_RADIUS
            return bool(in_region and abs(y) <= 0.05)
        return not any(
            self._native_placement(other, goal)
            for other in self.objects
            if other.startswith("obj") and other != obj
        )
