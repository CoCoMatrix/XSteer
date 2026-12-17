"""Native task subclasses: replace one actor, preserve mother layout/sequence."""

import importlib
import os
from pathlib import Path

import numpy as np
import sapien
import transforms3d as t3d
from envs.utils import Action, ArmTag

from . import assets
from .catalog import TASKS
from .checker_config import CHECKER_CONFIG as C
from .checkers import Evidence
from .geometry import upright


class SemanticMixin:
    category = ""
    subject_attr = ""

    def load_actors(self):
        super().load_actors()
        old = getattr(self, self.subject_attr)
        old_pose = old.get_pose()
        self.original_side = 1 if old_pose.p[0] > 0 else -1
        self.mother_subject_pose = np.r_[old_pose.p, old_pose.q].tolist()
        self.scene.remove_entity(old.actor)
        data = Path(os.environ.get("XSTEER_DATA", Path(__file__).resolve().parents[3] / "data"))
        cache = Path(
            os.environ.get("ROBOTWIN_SEMANTIC_CACHE", data / "robotwin/cache/semantic-assets")
        )
        # Canonical resting orientation; XY/layout and RNG sequence come from mother.
        self.subject = assets.create(
            self, self.category, sapien.Pose([*old_pose.p[:2], 0.742 + self.table_z_bias]), cache
        )
        setattr(self, self.subject_attr, self.subject)
        if self.category == "lobster":
            self.can_name = self.category
        if self.category == "seashell":
            self.object_name = self.category
        self.object_start_height = self.subject.get_pose().p[2]

    def setup_demo(self, **kwargs):
        super().setup_demo(**kwargs)
        self.evidence = Evidence(self)
        original_step = self.scene.step

        def step():
            original_step()
            self.evidence.sample()

        self.scene.step = step

    def support(self):
        return {
            "flashlight": lambda: self.target_box,
            "padlock": lambda: self.pad,
            "lobster": lambda: self.basket,
            "seashell": lambda: self.basket,
            "crab": lambda: self.skillet,
            "pepper_mill": lambda: self.pot,
        }[self.category]()

    def basket_contacts(self):
        if self.category not in ("lobster", "seashell"):
            return None
        if self.evidence.restored_contacts is not None:
            return self.evidence.restored_contacts
        name = self.subject.get_name()
        return (
            self.check_actors_contact(name, self.basket.get_name()),
            self.check_actors_contact(name, "table"),
        )

    def success_rubric(self, condition=None):
        if self.category in ("lobster", "seashell"):
            # Bind the native basket predicate to the replacement payload.
            p = self.subject.get_pose().p
            basket = self.basket.get_pose()
            in_contact, on_table = self.basket_contacts()
            return dict(
                basket_lifted=basket.p[2] - self.start_height > 0.02,
                object_lifted=p[2] - self.object_start_height > 0.02,
                basket_upright=basket.to_transformation_matrix()[2, 1] > 0.5,
                near_basket=np.sum(np.abs(p - basket.p)) < 0.15,
                basket_contact=in_contact,
                off_table=not on_table,
            )
        if self.category == "padlock":
            # The procedural padlock lies flat in its identity frame. Express
            # its rotation in the stapler's native resting frame.
            pose = self.stapler.get_pose()
            q = np.abs(t3d.quaternions.qmult(pose.q, [0.5, 0.5, 0.5, 0.5]))
            return dict(
                on_pad=np.all(np.abs(pose.p - self.pad.get_pose().p) < [0.02, 0.02, 0.01]),
                flat=np.ptp(q) < 0.02,
                grippers_open=self.is_left_gripper_open() and self.is_right_gripper_open(),
            )
        if self.category == "pepper_mill":
            # The mill's +Z is up. The can's +Y is up, at roll +90 degrees.
            pose = self.can.get_pose()
            native_q = t3d.quaternions.qmult(pose.q, [2**-0.5, 2**-0.5, 0, 0])
            roll, pitch, _ = np.rad2deg(t3d.euler.quat2euler(native_q))
            dx, dy, _ = pose.p - self.pot.get_pose().p
            return dict(
                same_side=0 < self.original_side * dx < 0.20,
                beside=abs(dy) < 0.035,
                upright=abs(roll - 90) < 15 and abs(pitch) < 15,
                height=pose.p[2] <= self.orig_z + 0.001,
                grippers_open=self.is_left_gripper_open() and self.is_right_gripper_open(),
            )
        return {"native_success": super().check_success()}

    def skillet_center(self):
        center_z = C["skillet_center_z_m"][self.skillet_id]
        return np.array([0, 0, center_z])

    def get_place_pose(self, actor, arm_tag, target_pose, functional_point_id=None, **kwargs):
        if actor is self.subject and self.category in ("padlock", "pepper_mill"):
            from envs.utils.transforms import _toPose

            target_pose = sapien.Pose(_toPose(target_pose).p, [0, 1, 0, 0])
            functional_point_id = 0
        return super().get_place_pose(
            actor, arm_tag, target_pose, functional_point_id=functional_point_id, **kwargs
        )

    def grasp_actor(self, actor, *args, **kwargs):
        if actor is self.subject and self.category in ("padlock", "lobster", "crab", "seashell"):
            kwargs.setdefault("grasp_dis", 0.0)
        if actor is self.subject and self.category == "crab":
            kwargs.setdefault("contact_point_id", [1, 2])
        return super().grasp_actor(actor, *args, **kwargs)

    def drop_actions(self, arm, center):
        ee = np.array(self.get_arm_pose(arm))
        offset = t3d.quaternions.quat2mat(ee[3:]).T @ (self.subject.get_pose().p - ee[:3])
        q = ee[3:]
        wrist = np.asarray(center) - t3d.quaternions.quat2mat(q) @ offset
        actions = []
        if self.category in ("lobster", "seashell"):
            actions.append(Action(arm, "move", target_pose=np.r_[wrist + [0, 0, 0.07], q]))
        actions.extend(
            [
                Action(arm, "move", target_pose=np.r_[wrist, q]),
                Action(arm, "open", target_gripper_pos=1.0),
            ]
        )
        return arm, actions

    def skillet_oracle(self):
        from envs.utils.transforms import get_align_matrix

        arm = ArmTag("right" if self.skillet.get_pose().p[0] > 0 else "left")
        self.move(
            self.grasp_actor(self.skillet, arm_tag=arm, pre_grasp_dis=0.07),
            self.grasp_actor(self.subject, arm_tag=arm.opposite, pre_grasp_dis=0.07),
        )
        self.move(
            self.move_by_displacement(arm, z=0.1, move_axis="arm"),
            self.move_by_displacement(arm.opposite, z=0.1),
        )
        # First use the mother's reachable holding pose, then correct residual
        # asset-dependent tilt around the measured pan centre.
        pose = np.array(self.get_arm_pose(arm))
        pose[:2] = [-0.1, -0.05] if arm == "left" else [0.1, -0.05]
        pose[2] -= 0.05
        pose[3:] = [-0.707, 0, -0.707, 0] if arm == "left" else [0, 0.707, 0, -0.707]
        self.move(self.move_to_pose(arm, pose))
        # A second wrist correction can roll the handle out of its grip. Only
        # correct again when the first move leaves the bowl outside the tilt limit.
        for correction in range(2):
            pan = self.skillet.get_pose()
            ee = np.array(self.get_arm_pose(arm))
            rotate = get_align_matrix(pan.to_transformation_matrix()[:3, 1], [0, 0, 1])
            wrist = pan.p - rotate @ (pan.p - ee[:3])
            q = t3d.quaternions.mat2quat(rotate @ t3d.quaternions.quat2mat(ee[3:]))
            self.move(self.move_to_pose(arm, np.r_[wrist, q]))
            if correction == 0 and upright(
                self.skillet, max_degrees=C["skillet_upright_max_degrees"]
            ):
                break
            for _ in range(50):
                self.scene.step()

        # Preserve the native release reference for the first holding pose.
        # After re-leveling, use the bowl center measured in the new release frame.
        target = self.skillet.get_functional_point(0, "pose").p + [0, 0, 0.08]
        self.move(self.move_by_displacement(arm.opposite, z=0.07))
        ee = np.array(self.get_arm_pose(arm.opposite))
        if correction:
            target = (self.skillet.get_pose() * sapien.Pose(self.skillet_center())).p + [
                0,
                0,
                0.075,
            ]
        high = target - (self.subject.get_pose().p - ee[:3])
        high[2] = ee[2]
        self.move(self.move_to_pose(arm.opposite, np.r_[high, ee[3:]]))
        ee = np.array(self.get_arm_pose(arm.opposite))
        if correction:
            target = (self.skillet.get_pose() * sapien.Pose(self.skillet_center())).p + [
                0,
                0,
                0.075,
            ]
        wrist = target - (self.subject.get_pose().p - ee[:3])
        self.move(self.move_to_pose(arm.opposite, np.r_[wrist, ee[3:]]))
        self.move((arm.opposite, [Action(arm.opposite, "open", target_gripper_pos=1.0)]))
        self.move(self.move_by_displacement(arm.opposite, z=0.04))

    def check_success(self):
        return hasattr(self, "evidence") and self.evidence.result()["success"]

    def play_once(self):
        if self.category in ("padlock", "pepper_mill"):
            arm = ArmTag("right" if self.original_side > 0 else "left")
            self.move(
                self.grasp_actor(self.subject, arm_tag=arm, pre_grasp_dis=0.1, grasp_dis=0.02)
            )
            self.move(self.move_by_displacement(arm, z=0.1))
            target = (
                self.pad.get_pose().p.copy()
                if self.category == "padlock"
                else self.target_pose.p.copy()
            )
            target[2] = 0.742 + self.table_z_bias
            # Bottom functional point aligns with support, rather than mesh-origin height.
            self.move(
                self.place_actor(
                    self.subject,
                    arm_tag=arm,
                    target_pose=sapien.Pose(target, [0, 1, 0, 0]),
                    functional_point_id=0,
                    pre_dis=0.08,
                    dis=0,
                    constrain="align",
                )
            )
        elif self.category in ("lobster", "seashell"):
            arm = self.arm_tag
            self.move(self.grasp_actor(self.subject, arm_tag=arm, pre_grasp_dis=0.08))
            self.move(self.move_by_displacement(arm, z=0.15))
            # Use the near half of the basket, clear of the central handle.
            target = self.basket.get_pose() * sapien.Pose([-0.055, 0.10, 0])
            center = target.p.copy()
            center[2] = self.basket.get_pose().p[2] + 0.12
            self.move(self.drop_actions(arm, center))
            self.move(self.move_by_displacement(arm, z=0.04))
            for _ in range(150):
                self.scene.step()
            self.move(self.back_to_origin(arm))
            self.move(self.grasp_actor(self.basket, arm_tag=arm.opposite, pre_grasp_dis=0.02))
            self.move(self.move_by_displacement(arm.opposite, z=0.05))
        elif self.category == "crab":
            self.skillet_oracle()
        else:
            super().play_once()
        self.info["semantic"] = {
            "category": self.category,
            "asset": self.subject.config["semantic_asset"],
        }
        return self.info


TASK_CLASSES = {}
for _task_id, mother, attr, category, _instruction, _family in TASKS:
    base = getattr(importlib.import_module("envs." + mother), mother)
    name = "Semantic_" + category
    cls = type(
        name,
        (SemanticMixin, base),
        dict(
            category=category,
            subject_attr=attr,
            __module__=__name__,
            __doc__=(
                f"Mother task: {mother}.\n"
                f"Change: replace only the manipulated object by {category}.\n"
                f"Success: native {mother} success + {category} as the bound payload."
            ),
        ),
    )
    globals()[name] = TASK_CLASSES[name] = cls
