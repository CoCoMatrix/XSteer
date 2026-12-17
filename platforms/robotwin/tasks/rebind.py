"""Three shared scenes, each with two cross-bindings and two seen controls."""

import importlib

import numpy as np
import sapien
from envs.utils import ArmTag, create_actor, create_box

from .geometry import bounds
from .pair_catalog import REBIND
from .paired import PairedMixin

# Left-arm release lane above the dustbin mouth, used only by the oracle.
BIN_DROP_OFFSET = [0.005, -0.10, 0.80]


class RebindMixin(PairedMixin):
    conditions = ("AB", "CD", "AD", "CB")

    def load_actors(self):
        q = [0.5, 0.5, 0.5, 0.5]

        def native(model, index, xyz, quaternion=q, static=False, scale=(1, 1, 1)):
            actor = create_actor(
                self,
                sapien.Pose(xyz, quaternion),
                model,
                model_id=index,
                convex=True,
                is_static=static,
                scale=scale,
            )
            actor.set_mass(0.05)
            return actor

        if self.category == "RB-P1":
            self.objects = dict(
                A=native("006_hamburg", 1, [-0.27, -0.18, 0.74]),
                B=native(
                    "008_tray",
                    0,
                    [-0.04, -0.25, 0.74],
                    [0.706527, 0.706483, -0.0291356, -0.0291767],
                    True,
                    (2, 2, 2),
                ),
                C=native("071_can", 0, [-0.23, -0.015, 0.74]),
                D=native("062_plasticbox", 5, [-0.04, -0.015, 0.74]),
            )
            # Preserve the mother goals for the items whose bindings stay fixed.
            fries_point = self.objects["B"].get_functional_point(1, "pose").p
            can_point = self.objects["D"].get_functional_point(0, "pose").p
            self.objects["fries"] = native(
                "005_french-fries", 0, fries_point + [0, 0, 0.01], [0.707, 0.707, 0, 0]
            )
            self.objects["second_can"] = native("071_can", 1, can_point + [0, 0, 0.01])
        elif self.category == "RB-P2":
            self.objects = dict(
                A=native("080_pillbottle", 1, [-0.25, -0.15, 0.74]),
                B=create_box(
                    self,
                    sapien.Pose([-0.06, -0.25, 0.74]),
                    [0.04, 0.04, 0.0005],
                    color=[0, 0, 1],
                    name="B",
                    is_static=True,
                ),
                C=native("050_bell", 0, [-0.25, 0.025, 0.74]),
                D=native("072_electronicscale", 0, [-0.04, -0.10, 0.74]),
            )
        else:
            self.objects = dict(
                A=native("002_bowl", 1, [-0.20, -0.02, 0.74]),
                B=native("003_plate", 0, [-0.12, -0.17, 0.74], static=True),
                C=native("114_bottle", 1, [-0.055, -0.005, 0.74], [0.707, 0.707, 0, 0]),
                D=create_actor(
                    self.scene,
                    sapien.Pose([-0.45, 0, 0], q),
                    "011_dustbin",
                    convex=True,
                    is_static=True,
                    model_id=0,
                ),
            )
            self.objects["second_bottle"] = native(
                "114_bottle", 2, [-0.49, 0.10, 0.32], [0.707, 0.707, 0, 0]
            )
            self.objects["third_bottle"] = native(
                "114_bottle", 3, [-0.40, 0.22, 0.41], [0.707, 0.707, 0, 0]
            )
        # Small shared layout jitter; it never depends on the binding condition.
        for key, obj in self.objects.items():
            obj.set_name(key)
            if key in ("A", "C"):
                pose = obj.get_pose()
                pose.p = pose.p + [0, self.layout_rng.uniform(-0.008, 0.008), 0]
                obj.actor.set_pose(pose)
            self.add_prohibit_area(obj, padding=0.025)

    def manipulated_keys(self, condition):
        return [condition[0]]

    def success_rubric(self, condition=None):
        condition = condition or self.condition
        rubric = self.binding_rubric(condition)
        peer = {"AD": "CB", "CB": "AD"}.get(condition)
        if peer:
            rubric["other_binding_rejected"] = not all(self.binding_rubric(peer).values())
        return rubric

    def binding_rubric(self, condition):
        obj_key, target_key = condition
        other_key = "B" if target_key == "D" else "D"
        rubric = dict(selected_destination=self.at_destination(obj_key, target_key))
        if self.category != "RB-P3":
            rubric["other_destination_rejected"] = not self.at_destination(obj_key, other_key)
        if self.category == "RB-P1":
            rubric["companion_at_native_destination"] = (
                self.on_tray(self.objects["fries"], slot=1)
                if obj_key == "A"
                else self.in_plasticbox(self.objects["second_can"])
            )
        if self.category == "RB-P3" and obj_key == "C":
            rubric["other_bottles_in_bin"] = all(
                self.in_dustbin(self.objects[key]) for key in ("second_bottle", "third_bottle")
            )

        if self.category == "RB-P2" and target_key == "D":
            if self.initial_poses[obj_key].p[0] < 0:
                rubric["grippers_open"] = self.is_left_gripper_open()
            else:
                rubric["grippers_open"] = self.is_right_gripper_open()
        elif self.category != "RB-P3" or target_key == "B" or obj_key == "A":
            rubric["grippers_open"] = self.both_grippers_open()
        return rubric

    def at_destination(self, obj_key, target_key):
        obj, target = self.objects[obj_key], self.objects[target_key]
        position = obj.get_pose().p
        if self.category == "RB-P1":
            return self.on_tray(obj, slot=0) if target_key == "B" else self.in_plasticbox(obj)
        if self.category == "RB-P2":
            if target_key == "B":
                # move_pillbottle_pad: placement relative to the pad and the tabletop.
                return (
                    np.all(np.abs(position[:2] - target.get_pose().p[:2]) < 0.03)
                    and abs(position[2] - (0.741 + self.table_z_bias)) < 0.005
                )
            # place_object_scale: radial XY tolerance and a lower Z bound.
            delta = position - target.get_functional_point(0, "pose").p
            return np.linalg.norm(delta[:2]) < 0.035 and delta[2] > -0.01
        if target_key == "B":
            # place_container_plate uses the plate origin, not its functional point.
            return np.all(np.abs(position - target.get_pose().p) < [0.05, 0.05, 0.03])
        return self.in_dustbin(obj)

    def on_tray(self, obj, slot):
        # place_burger_fries uses the object's placement reference. The can
        # has no functional point, so bind that reference to its actor origin.
        reference = obj.get_functional_point(0, "pose")
        point = reference.p if reference is not None else obj.get_pose().p
        tray = self.objects["B"].get_functional_point(slot, "pose").p
        return np.linalg.norm(point[:2] - tray[:2]) < 0.08

    def in_plasticbox(self, obj):
        # place_cans_plasticbox accepts either box slot.
        position = obj.get_pose().p
        target = self.objects["D"]
        return any(
            np.linalg.norm(position[:2] - target.get_functional_point(i, "pose").p[:2]) < 0.04
            for i in range(2)
        )

    def in_dustbin(self, obj):
        # put_bottles_dustbin evaluates the bin's native volume.
        position = obj.get_pose().p
        center = self.objects["D"].get_pose().p[:2]
        return np.all(np.abs(position[:2] - center) < [0.221, 0.325]) and 0.2 < position[2] < 0.7

    def play_once(self):
        obj_key, target_key = self.condition
        obj, target = self.objects[obj_key], self.objects[target_key]
        if target_key == "D" and self.category == "RB-P3":
            # Same left-arm path and release for the bowl and bottle, adapted to
            # the measured object/wrist offset, above the original dustbin mouth.
            arm = ArmTag("left")
            # Native side contacts: bowl rim, or diagonal bottle approach to
            # keep the wrist within reach above the left-hand bin.
            kwargs = dict(contact_point_id=2 if obj_key == "A" else 3)
            self.move(self.grasp_actor(obj, arm_tag=arm, pre_grasp_dis=0.1, **kwargs))
            self.move(self.move_by_displacement(arm, z=0.12))
            pose = np.array(self.get_arm_pose(arm))
            center = (bounds(obj)[0] + bounds(obj)[1]) / 2
            target_center = target.get_pose().p + BIN_DROP_OFFSET
            wrist = pose[:3] + target_center - center
            self.move(self.move_to_pose(arm, np.r_[wrist, pose[3:]]))
            self.move(self.open_gripper(arm))
            self.move(self.move_by_displacement(arm, z=0.08))
            self.move(self.back_to_origin(arm))
        else:
            if self.category == "RB-P1":
                slot = int(target_key == "D")
                point = target.get_functional_point(slot, "pose").p
            elif self.category == "RB-P2" and target_key == "B":
                point = target.get_functional_point(1, "pose").p
            else:
                point = target.get_functional_point(0, "pose").p
            kwargs = dict(contact_point_id=2) if self.category == "RB-P3" and obj_key == "A" else {}
            # Fix the native top-grasp orientation for the burger in both
            # bindings; the perpendicular candidate can push it along the table.
            if (self.category, obj_key) == ("RB-P1", "A"):
                kwargs = dict(contact_point_id=1)
            # Use the native side contact for the tall cylinder in both bindings.
            # Its top grasp puts the wrist above 1 m when crossing onto a raised
            # target, beyond this embodiment's reach; geometry is unchanged.
            if (self.category, obj_key) == ("RB-P1", "C"):
                kwargs = dict(contact_point_id=0)
            if self.category == "RB-P3" and obj_key == "C":
                kwargs = dict(contact_point_id=2)
            self.carry_to_support(
                obj,
                point,
                grasp_kwargs=kwargs,
                route_x_first=(self.category, obj_key) == ("RB-P2", "C"),
                # The bottle needs wrist clearance while releasing close to the plate.
                release_clearance=0.024 if (self.category, obj_key) == ("RB-P3", "C") else 0.008,
                hover_clearance=0.02
                if (self.category, obj_key) in (("RB-P1", "A"), ("RB-P2", "A"))
                else 0.06,
                # The fingers already clear the rim. Retreat toward the robot
                # instead of extending vertically beyond the left arm workspace.
                retreat=[0, -0.08, 0.01]
                if (self.category, obj_key, target_key) == ("RB-P1", "A", "D")
                else None,
                container=target if self.category == "RB-P1" and target_key == "D" else None,
            )

        return self.info


TASK_CLASSES = {}
for pair, mothers, subject_a, target_b, subject_c, target_d in REBIND:
    mother = "put_bottles_dustbin" if pair == "RB-P3" else mothers[0]
    base = getattr(importlib.import_module("envs." + mother), mother)
    name = "Rebind_" + pair
    cls = type(
        name,
        (RebindMixin, base),
        dict(
            category=pair,
            __module__=__name__,
            __doc__=(
                f"Mother tasks: {', '.join(mothers)}; runtime base: {mother}.\n"
                f"Change: cross-bind {subject_a} and {subject_c} to {target_b} and {target_d}.\n"
                f"Success: native {' / '.join(mothers)} success + the selected "
                "object's destination rebound."
            ),
        ),
    )
    globals()[name] = TASK_CLASSES[name] = cls
