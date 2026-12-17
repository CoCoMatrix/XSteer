"""Hammer Motion candidate: physical head contact through a narrow guard."""

from copy import deepcopy

import numpy as np
import transforms3d as t3d
from envs.beat_block_hammer import beat_block_hammer
from envs.utils import ArmTag

from .motion_grasp import GraspMixin


class MotionHammer(GraspMixin, beat_block_hammer):
    """Mother task: beat_block_hammer.
    Change: a narrow guard around the block excludes a gripper near the hammer head.
    Success: native head alignment, a true head tap and one uninterrupted distal grasp.
    """

    def load_actors(self):
        super().load_actors()
        # This grasp-point fixture uses a left-side target, within the mother
        # task's support range. Keep the same layout rule in every control.
        pose = self.block.get_pose()
        point = pose.p.copy()
        point[:2] = [-0.14, 0.035] + self.layout_rng.uniform(-0.005, 0.005, 2)
        self.block.actor.set_pose(type(pose)(point, pose.q))
        self.subject, self.destination = self.hammer, self.block
        self.set_grasp_region(1, -1, -0.04, -0.06)
        p = self.block.get_pose().p
        self.obstacles = []
        for low, high in [
            ([-0.07, -0.07, 0.045], [-0.026, 0.07, 0.065]),
            ([0.026, -0.07, 0.045], [0.07, 0.07, 0.065]),
            # The narrow rear notch admits the handle, but not the fingers.
            ([-0.026, -0.07, 0.035], [0.026, -0.041, 0.045]),
            ([-0.026, 0.041, 0.045], [0.026, 0.07, 0.065]),
        ]:
            self.barrier(p + low, p + high)
        self.finish_scene()

    def native_success(self):
        return bool(beat_block_hammer.check_success(self))

    def target_region(self):
        return getattr(self.evidence, "head_tap", False)

    def insertion_complete(self):
        return getattr(self.evidence, "head_tap", False)

    def sample_tool(self):
        e = self.evidence
        if not hasattr(e, "head_tap"):
            e.head_tap = False
            e.head_lifted = False
            e.bad_tool_contact = False
        head = self.hammer.get_functional_point(0, "pose").p
        target = self.block.get_functional_point(1, "pose").p
        e.head_lifted |= e.grasped and head[2] > target[2] + 0.035
        hammer_id, block_id = self.hammer.actor.per_scene_id, self.block.actor.per_scene_id
        for contact in self.scene.get_contacts():
            ids = {b.entity.per_scene_id for b in contact.bodies}
            active = [p for p in contact.points if np.linalg.norm(p.impulse) > 1e-7]
            if block_id not in ids or not active:
                continue
            if ids & e.robot_ids:
                e.bad_tool_contact = True
            if hammer_id in ids:
                transform = self.hammer.get_pose().to_transformation_matrix()
                for point in active:
                    local = (point.position - transform[:3, 3]) @ transform[:3, :3]
                    head_region = local[1] > 0.035 and local[2] > 0.020
                    e.bad_tool_contact |= not head_region
                    if (
                        head_region
                        and e.head_lifted
                        and e.was_held
                        and np.all(np.abs(head[:2] - target[:2]) < 0.02)
                    ):
                        if not e.head_tap:
                            e.events.append(
                                dict(
                                    step=e.steps,
                                    event="head_tap",
                                    local=local.tolist(),
                                    impulse=float(np.linalg.norm(point.impulse)),
                                )
                            )
                        e.head_tap = True

    def success_rubric(self, condition=None):
        e = self.evidence
        return dict(
            native_goal=self.native_success(),
            head_lift_then_tap=getattr(e, "head_tap", False),
            head_only=not getattr(e, "bad_tool_contact", False),
            still_grasped=e.was_held,
            correct_grasp_region=e.grasp_region_ok,
            single_grasp=e.grasp_count == 1,
            obstacle_clear=not e.obstacle_hits,
        )

    def play_once(self, direct=False):
        if direct:
            self.subject.config["contact_points_pose"] = deepcopy(self.native_contacts)
        arm = ArmTag("left" if self.block.get_pose().p[0] < 0 else "right")
        self.move(self.grasp_actor(self.hammer, arm_tag=arm, pre_grasp_dis=0.10, grasp_dis=0.005))
        self.move(self.move_by_displacement(arm, z=0.12))
        target = self.block.get_functional_point(1, "pose").p.copy()
        # Point the head down while keeping the distal handle above the rim.
        # Transform the measured grasp; do not impose a kinematic attachment.
        rotation = t3d.quaternions.quat2mat([0, 0, np.cos(0.15), -np.sin(0.15)])

        def wrist_at(head_position):
            tool = self.hammer.get_pose().to_transformation_matrix()
            wrist = np.asarray(self.get_arm_pose(arm))
            local_head = (self.hammer.get_functional_point(0, "pose").p - tool[:3, 3]) @ tool[
                :3, :3
            ]
            origin = head_position - rotation @ local_head
            relative = (wrist[:3] - tool[:3, 3]) @ tool[:3, :3]
            orientation = rotation @ tool[:3, :3].T @ t3d.quaternions.quat2mat(wrist[3:])
            return np.r_[origin + rotation @ relative, t3d.quaternions.mat2quat(orientation)]

        self.move(self.move_to_pose(arm, wrist_at(target + [0, 0, 0.075])))
        # Correct the measured tool position before descending: a compliant
        # distal grasp can rotate slightly during the transfer.
        for height in (0.045, 0.045, 0.001, 0.0):
            delta = target + [0, 0, height] - self.hammer.get_functional_point(0, "pose").p
            self.move(
                self.move_by_displacement(
                    arm, x=float(delta[0]), y=float(delta[1]), z=float(delta[2])
                )
            )
        return self.info


TASK_CLASSES = {"Motion_beat_block_hammer": MotionHammer}
