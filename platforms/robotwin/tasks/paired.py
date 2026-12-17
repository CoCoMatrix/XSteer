"""Shared condition binding and physical oracle primitives for paired scenes."""

import numpy as np
from envs.utils import ArmTag

from .checkers import Evidence
from .geometry import bounds


class PairedMixin:
    conditions = ("A", "B")

    def setup_demo(self, **kwargs):
        self.condition = kwargs.pop("condition", self.conditions[0])
        if self.condition not in self.conditions:
            raise ValueError(f"Unknown condition {self.condition}")
        self.scene_seed = kwargs.get("seed", 0)
        self.layout_rng = np.random.default_rng(self.scene_seed)
        super().setup_demo(**kwargs)
        self.initial_poses = {name: obj.get_pose() for name, obj in self.objects.items()}
        self.evidence = Evidence(self)
        step = self.scene.step

        def record():
            step()
            self.evidence.sample()

        self.scene.step = record

    def check_success(self):
        return hasattr(self, "evidence") and self.evidence.result()["success"]

    def both_grippers_open(self):
        return self.is_left_gripper_open() and self.is_right_gripper_open()

    def move(self, *actions, **kwargs):
        result = super().move(*actions, **kwargs)
        if hasattr(self, "evidence") and not self.plan_success:
            self.evidence.events.append(
                dict(
                    step=self.evidence.steps,
                    event="planning_failure",
                    actions=[str(action) for arm, sequence in actions for action in sequence],
                )
            )
            raise RuntimeError("Robot primitive failed: " + str(self.evidence.events[-1]))
        return result

    def transport(
        self, obj, target, *, bottom=False, grasp_kwargs=None, align=False, vertical=False
    ):
        """Native grasp/place primitives with physical carry, release and retreat."""
        arm = ArmTag("left" if obj.get_pose().p[0] < 0 else "right")
        self.move(self.grasp_actor(obj, arm_tag=arm, pre_grasp_dis=0.09, **(grasp_kwargs or {})))
        self.move(self.move_by_displacement(arm, z=0.14))
        self.move(
            self.place_actor(
                obj,
                arm_tag=arm,
                target_pose=target,
                functional_point_id=0 if bottom else None,
                pre_dis=0.08,
                dis=0.003,
                constrain="align" if align else "free",
                pre_dis_axis="fp" if vertical else "grasp",
            )
        )
        self.move(self.move_by_displacement(arm, z=0.09))
        self.move(self.back_to_origin(arm))
        return arm

    def carry_to_support(
        self,
        obj,
        point,
        *,
        grasp_kwargs=None,
        container=None,
        hover_clearance=0.06,
        release_clearance=0.008,
        route_x_first=False,
        retreat=None,
    ):
        """Carry with the measured grasp offset; keep the initial upright attitude."""
        import transforms3d as t3d

        arm = ArmTag("left" if obj.get_pose().p[0] < 0 else "right")
        initial_rotation = obj.get_pose().to_transformation_matrix()[:3, :3].copy()
        self.move(self.grasp_actor(obj, arm_tag=arm, pre_grasp_dis=0.09, **(grasp_kwargs or {})))
        self.move(self.move_by_displacement(arm, z=0.10))
        pose = np.array(self.get_arm_pose(arm))
        rotation = initial_rotation @ obj.get_pose().to_transformation_matrix()[:3, :3].T
        wrist_q = t3d.quaternions.mat2quat(rotation @ t3d.quaternions.quat2mat(pose[3:]))
        # Rotate about the actual object origin, not about a guessed grasp point.
        wrist = obj.get_pose().p + rotation @ (pose[:3] - obj.get_pose().p)
        self.move(self.move_to_pose(arm, np.r_[wrist, wrist_q]))
        point = np.array(point, dtype=float)
        if container is not None:
            from types import SimpleNamespace

            ids = set().union(*self.evidence.fingers[str(arm)])
            finger_bottom = min(
                bounds(SimpleNamespace(actor=link.entity, config={}))[0][2]
                for link in getattr(self.robot, str(arm) + "_entity").get_links()
                if link.entity.per_scene_id in ids
            )
            offset = finger_bottom - bounds(obj)[0][2]
            point[2] = max(point[2], bounds(container)[1][2] + 0.006 - offset)
            self.evidence.events.append(
                dict(
                    step=self.evidence.steps,
                    event="container_release_clearance",
                    base_height_m=float(point[2]),
                    finger_bottom_offset_m=float(offset),
                )
            )
        pose = np.array(self.get_arm_pose(arm))
        base_center = np.r_[obj.get_pose().p[:2], bounds(obj)[0][2]]
        wrist = pose[:3] + point - base_center
        high = wrist.copy()
        high[2] = wrist[2] + hover_clearance
        if route_x_first:
            waypoint = high.copy()
            waypoint[1] = pose[1]
            waypoint[2] = min(waypoint[2], 0.95)
            self.move(self.move_to_pose(arm, np.r_[waypoint, pose[3:]]))
        self.move(self.move_to_pose(arm, np.r_[high, pose[3:]]))
        # Re-measure after translation to account for compliant finger contact.
        pose = np.array(self.get_arm_pose(arm))
        base_center = np.r_[obj.get_pose().p[:2], bounds(obj)[0][2]]
        wrist = pose[:3] + point - base_center + [0, 0, release_clearance]
        self.move(self.move_to_pose(arm, np.r_[wrist, pose[3:]]))
        for _ in range(50):
            self.scene.step()
        self.move(self.open_gripper(arm))
        delta = (
            retreat
            if retreat is not None
            else [
                0,
                0,
                0.05
                if self.get_arm_pose(arm)[2] > 0.96 and self.get_arm_pose(arm)[1] > -0.15
                else 0.12,
            ]
        )
        self.move(self.move_by_displacement(arm, x=delta[0], y=delta[1], z=delta[2]))
        self.move(self.back_to_origin(arm))
