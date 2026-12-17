"""Spatial and ranking families on native seen assets and geometry-selected referents."""

import importlib

import numpy as np
import sapien
from envs.stack_blocks_two import stack_blocks_two
from envs.utils import ArmTag, create_actor, create_box

from .geometry import local_vertices
from .pair_catalog import ORDER_REBIND, SPATIAL
from .paired import PairedMixin


class SpatialMixin(PairedMixin):
    def load_actors(self):
        rng = self.layout_rng
        q = [0.5, 0.5, 0.5, 0.5]
        if self.category == "cup_selection":
            self.objects = {}
            # Swap instance IDs independently of visible position, including the first two seeds.
            sides = (-1, 1) if self.scene_seed % 2 == 0 else (1, -1)
            for i, side in enumerate(sides):
                cup = create_actor(
                    self,
                    sapien.Pose([side * 0.23, -0.10 + rng.uniform(-0.02, 0.02), 0.74], q),
                    "021_cup",
                    model_id=0,
                    convex=True,
                )
                self.objects[f"cup_{i}"] = cup
            self.coaster = create_actor(
                self,
                sapien.Pose([0, -0.14, 0.74], q),
                "019_coaster",
                model_id=0,
                convex=True,
                is_static=True,
            )
            self.objects["coaster"] = self.coaster
        elif self.category == "pad_selection":
            self.mouse_id = int(rng.integers(0, 3))
            self.mouse = create_actor(
                self,
                sapien.Pose([-0.23, -0.10, 0.74], q),
                "047_mouse",
                model_id=self.mouse_id,
                convex=True,
            )
            self.mouse.set_mass(0.05)
            self.objects = {"mouse": self.mouse}
            for i, y in enumerate((-0.22, 0.025) if self.scene_seed % 2 == 0 else (0.025, -0.22)):
                self.objects[f"pad_{i}"] = create_box(
                    self,
                    sapien.Pose([-0.075, y, 0.74]),
                    [0.035, 0.065, 0.0005],
                    color=[0, 0, 1],
                    name=f"pad_{i}",
                    is_static=True,
                )
        elif self.category == "front_back":
            self.objects = {}
            for name, model, xy in (
                ("car", "057_toycar", [-0.24, -0.12]),
                ("bell", "050_bell", [-0.06, -0.13]),
            ):
                self.objects[name] = create_actor(
                    self, sapien.Pose([*xy, 0.74], q), model, model_id=0, convex=True
                )
                self.objects[name].set_mass(0.05)
        else:
            super().load_actors()
            labels = (
                ("red", "green")
                if self.category == "stack_beside"
                else (
                    ("red", "green", "blue")
                    if self.category == "rgb_order"
                    else ("large", "medium", "small")
                )
            )
            self.objects = {name: getattr(self, f"block{i}") for i, name in enumerate(labels, 1)}
        for key, obj in self.objects.items():
            obj.set_name(key)
            self.add_prohibit_area(obj, padding=0.03)

    def ordered_keys(self):
        if self.category == "cup_selection":
            return sorted(("cup_0", "cup_1"), key=lambda k: self.initial_poses[k].p[0])
        if self.category == "pad_selection":
            return sorted(("pad_0", "pad_1"), key=lambda k: self.initial_poses[k].p[1])
        if self.category == "size_order":
            # Measured extent, not creation order or color.
            return sorted(
                self.objects,
                key=lambda k: np.prod(np.ptp(local_vertices(self.objects[k]), axis=0)),
                reverse=True,
            )
        return ["red", "green", "blue"]

    def success_rubric(self, condition=None):
        condition = condition or self.condition
        o = self.objects
        if self.category == "cup_selection":
            left, right = self.ordered_keys()
            target = self.coaster.get_functional_point(0, "pose").p

            def on_coaster(key):
                delta = o[key].get_functional_point(0, "pose").p - target
                return np.linalg.norm(delta[:2]) < 0.035 and abs(delta[2]) < 0.015

            selected, other = (left, right) if condition == "A" else (right, left)
            return dict(
                on_coaster=on_coaster(selected),
                other_off_coaster=not on_coaster(other),
                grippers_open=self.both_grippers_open(),
            )
        if self.category == "pad_selection":
            near, far = self.ordered_keys()
            selected, other = (near, far) if condition == "A" else (far, near)
            p, q = self.mouse.get_pose().p, abs(self.mouse.get_pose().q)

            def on_pad(key):
                return np.all(abs(p[:2] - o[key].get_pose().p[:2]) < [0.015, 0.012])

            return dict(
                on_selected_pad=on_pad(selected),
                other_pad_rejected=not on_pad(other),
                orientation=abs(q[2] * q[3] - 0.49) < 0.015 or abs(q[0] * q[1] - 0.49) < 0.015,
                grippers_open=self.both_grippers_open(),
            )
        if self.category == "front_back":
            delta = o["car"].get_pose().p - o["bell"].get_pose().p
            return dict(
                direction=delta[1] < 0 if condition == "A" else delta[1] > 0,
                aligned=abs(delta[0]) < 0.05,
                distance=0.08 < np.linalg.norm(delta[:2]) < 0.20,
                grippers_open=self.both_grippers_open(),
            )
        if self.category == "stack_beside":
            if condition == "A":
                return {"stacked": stack_blocks_two.check_success(self)}
            red, green = o["red"].get_pose().p, o["green"].get_pose().p
            # Rebind the native stack offset to the two symmetric table regions
            # beside red, retaining the mother's per-axis tolerances.
            dx, dy, dz = green - red
            return dict(
                beside=np.all(np.abs([abs(dx) - 0.09, dy, dz]) < [0.025, 0.025, 0.012]),
                on_table_level=abs(green[2] - self.initial_poses["green"].p[2]) < 0.012,
                grippers_open=self.both_grippers_open(),
            )
        keys = self.ordered_keys()
        if condition == "B":
            keys = keys[::-1]
        p = np.array([o[k].get_pose().p for k in keys])
        steps = np.diff(p[:, :2], axis=0)
        return dict(
            order=np.all(steps[:, 0] > 0),
            spacing=np.all(np.abs(steps) < [0.13, 0.03]),
            grippers_open=self.both_grippers_open(),
        )

    def manipulated_keys(self, condition):
        if self.category == "cup_selection":
            return [self.ordered_keys()[condition == "B"]]
        if self.category == "pad_selection":
            return ["mouse"]
        if self.category == "front_back":
            return ["car"]
        return list(self.objects)

    def play_once(self):
        o = self.objects
        if self.category == "cup_selection":
            key = self.ordered_keys()[self.condition == "B"]
            arm = ArmTag("left" if o[key].get_pose().p[0] < 0 else "right")
            self.move(self.close_gripper(arm, pos=0.6))
            self.transport(
                o[key],
                self.coaster.get_functional_point(0),
                bottom=True,
                grasp_kwargs=dict(contact_point_id=2 if arm == "left" else 0),
            )
        elif self.category == "pad_selection":
            key = self.ordered_keys()[self.condition == "B"]
            self.transport(self.mouse, [*o[key].get_pose().p, 0, 0, 0, 1], align=True)
        elif self.category == "front_back":
            target = o["bell"].get_pose().p.copy()
            target[1] += -0.145 if self.condition == "A" else 0.145
            target[2] = 0.741 + self.table_z_bias
            self.carry_to_support(o["car"], target)
        elif self.category == "stack_beside":
            target = [0, -0.13, 0.741 + self.table_z_bias, 0, 1, 0, 0]
            self.transport(o["red"], target, bottom=True, align=True)
            for _ in range(150):
                self.scene.step()
            target = (
                o["red"].get_functional_point(1)
                if self.condition == "A"
                else [
                    0.09 if o["green"].get_pose().p[0] > 0 else -0.09,
                    -0.13,
                    0.741 + self.table_z_bias,
                    0,
                    1,
                    0,
                    0,
                ]
            )
            self.transport(o["green"], target, bottom=True, align=True)
        else:
            keys = self.ordered_keys()
            xs = [-0.095, 0, 0.095] if self.condition == "A" else [0.095, 0, -0.095]
            placements = list(zip(keys, xs, strict=True))
            if self.category == "size_order":
                # Preserve the mother's small-to-large execution order. The
                # instruction specifies the final order, not temporal order.
                placements.reverse()
            for key, x in placements:
                self.transport(
                    o[key],
                    [x, -0.17, 0.741 + self.table_z_bias, 0, 1, 0, 0],
                    bottom=True,
                    align=True,
                    vertical=self.category == "size_order",
                )
        return self.info


TASK_DESIGN = {
    "cup_selection": "initial left/right cup and exclusion of the other cup",
    "pad_selection": "the mat selected by distance from the robot",
    "front_back": "the instructed sign on the robot's depth axis",
    "stack_beside": "the instructed stack or table-side relative offset",
    "rgb_order": "the instructed direction of color order",
    "size_order": "the instructed direction of size order",
}

TASK_CLASSES = {}
# The ranking families share this implementation but belong to Rebind: their order is
# fixed by the mother's native predicate, so the reversed order is a binding contrary
# to the trained habit rather than a spatial referent. See pair_catalog.ORDER_REBIND.
for prefix, table in (("Spatial_", SPATIAL), ("Rebind_", ORDER_REBIND)):
    for mother, category, _, _ in table:
        base = getattr(importlib.import_module("envs." + mother), mother)
        name = prefix + category
        factor = TASK_DESIGN[category]
        cls = type(
            name,
            (SpatialMixin, base),
            dict(
                category=category,
                __module__=__name__,
                __doc__=(
                    f"Mother task: {mother}.\n"
                    f"Change: {factor}.\n"
                    f"Success: native {mother} success + {factor}."
                ),
            ),
        )
        globals()[name] = TASK_CLASSES[name] = cls
