"""Grasp-region Motion candidates retaining the native assets and destinations."""

from copy import deepcopy

import numpy as np
import sapien
from envs.place_phone_stand import place_phone_stand
from envs.place_shoe import place_shoe
from envs.utils import ArmTag, create_actor

from .geometry import local_vertices
from .motion import MotionMixin


class GraspMixin(MotionMixin):
    def set_grasp_region(self, axis, direction, threshold, grasp_coordinate):
        self.region_axis = axis
        self.region_direction = direction
        self.region_threshold = threshold
        self.native_contacts = deepcopy(self.subject.config["contact_points_pose"])
        points = deepcopy(self.native_contacts)
        for matrix in points:
            matrix[axis][3] = grasp_coordinate / self.subject.config["scale"][axis]
        self.subject.config["contact_points_pose"] = points

    def grasp_region(self, point):
        return self.region_direction * (point[self.region_axis] - self.region_threshold) >= 0

    def success_rubric(self, condition=None):
        e = self.evidence
        return dict(
            native_goal=self.native_success(),
            target_region=self.target_region(),
            released=self.both_grippers_open(),
            supported=e.supported,
            stable=e.settled(),
            physically_grasped=e.grasped,
            correct_grasp_region=e.grasp_region_ok,
            single_grasp=e.grasp_count == 1,
            no_early_release=not e.early_release,
            obstacle_clear=not e.obstacle_hits,
        )

    def insertion_complete(self):
        return self.target_region()


class MotionPhone(GraspMixin, place_phone_stand):
    """Mother task: place_phone_stand.
    Change: a guide slot leaves only the upper phone region accessible during insertion.
    Success: native functional-point goal with supported insertion and one upper-end grasp.
    """

    def load_actors(self):
        self.phone_id, self.stand_id = 1, 1
        self.phone = self.subject = create_actor(
            self,
            sapien.Pose([-0.20, -0.16, 0.74], [0.707, 0.707, 0, 0]),
            "077_phone",
            model_id=1,
            convex=True,
        )
        self.phone.set_mass(0.01)
        self.stand = self.destination = create_actor(
            self,
            sapien.Pose([-0.14, 0.04, 0.74], [0.707, 0.707, 0, 0]),
            "078_phonestand",
            model_id=1,
            convex=True,
            is_static=True,
        )
        self.set_grasp_region(0, 1, 0.025, 0.052)
        self.obstacles = []
        # Target pose derived from the native functional frames, never from an oracle label.
        target = self.stand.get_functional_point(0, "matrix")
        local = np.asarray(self.phone.config["functional_matrix"][0]).copy()
        local[:3, 3] *= self.phone.config["scale"]
        self.phone_target = target @ np.linalg.inv(local)
        points = local_vertices(self.phone) @ self.phone_target[:3, :3].T + self.phone_target[:3, 3]
        low, high = points.min(0), points.max(0)
        # Two rails flank the lower phone width. Upper grasp stays above their tops.
        self.slot_bottom = float(low[2])
        self.slot_top = float(low[2] + 0.055)
        width_axis = int(np.argmax(high[:2] - low[:2]))
        thickness_axis = 1 - width_axis
        self.slot_axis = thickness_axis
        self.slot_bounds = (low.copy(), high.copy())
        for sign in (-1, 1):
            a, b = low.copy(), high.copy()
            a[2], b[2] = self.slot_bottom - 0.04, self.slot_top
            boundary = low[thickness_axis] - 0.006 if sign < 0 else high[thickness_axis] + 0.006
            a[thickness_axis], b[thickness_axis] = (
                (boundary - 0.012, boundary) if sign < 0 else (boundary, boundary + 0.012)
            )
            a[width_axis] -= 0.008
            b[width_axis] += 0.008
            self.barrier(a, b)
        self.finish_scene()

    def native_success(self):
        return bool(place_phone_stand.check_success(self))

    def motion_support_ids(self):
        return {self.stand.actor.per_scene_id}

    def target_region(self):
        point = np.asarray(self.phone.get_functional_point(0))[:3]
        target = np.asarray(self.stand.get_functional_point(0))[:3]
        # The native functional frame sits above the stand's actual supporting lip.
        # Require the bottom end inside the lower guide volume; settling downward
        # after insertion is valid, while stopping above the opening is not.
        return bool(
            np.all(np.abs(point[:2] - target[:2]) < 0.025)
            and self.slot_bottom - 0.04 < point[2] < self.slot_bottom + 0.012
        )

    def play_once(self, direct=False):
        arm = ArmTag("left")
        if direct:
            self.subject.config["contact_points_pose"] = deepcopy(self.native_contacts)
        self.move(self.grasp_actor(self.phone, arm_tag=arm, pre_grasp_dis=0.08))
        self.move(self.move_by_displacement(arm, z=0.12))
        wrist = np.asarray(
            self.get_place_pose(
                self.phone,
                arm,
                self.stand.get_functional_point(0),
                functional_point_id=0,
                constrain="align",
                pre_dis=0.0,
            )
        )
        above = wrist.copy()
        above[2] += 0.14
        self.move(self.move_to_pose(arm, above))
        self.move(self.move_to_pose(arm, wrist))
        self.move(self.open_gripper(arm))
        self.move(self.move_by_displacement(arm, z=0.08))
        return self.info


class MotionShoe(GraspMixin, place_shoe):
    """Mother task: place_shoe.
    Change: a low cover admits the toe while excluding a gripper on the forefoot.
    Success: native mat pose, supported release and a single heel grasp through insertion.
    """

    def load_actors(self):
        super().load_actors()
        # Freeze one official, heel-graspable model before evaluation. The native
        # mat requires toe-left insertion, so its approach lies on the right.
        # Use this same deterministic fixture for guarded and open controls.
        pose = self.shoe.get_pose()
        pose.p = [abs(pose.p[0]), pose.p[1], pose.p[2]]
        self.scene.remove_entity(self.shoe.actor)
        self.shoe_id = 5
        self.shoe = create_actor(self, pose, "041_shoe", convex=True, model_id=self.shoe_id)
        self.subject, self.destination = self.shoe, self.target_block
        # Region endpoints follow the selected official collision mesh.
        points = local_vertices(self.shoe)
        low = points.min(0)
        self.set_grasp_region(2, -1, low[2] * 0.35, low[2] * 0.7)
        self.obstacles = []
        # Native target maps local +Z (toe) to world -X; heel remains outside at +X.
        toe_height = float(points[points[:, 2] >= 0.015, 1].max())
        cover_z = 0.74 + toe_height + 0.016
        self.barrier([-0.14, -0.14, cover_z], [-0.015, -0.02, cover_z + 0.02])
        self.barrier([-0.14, -0.15, 0.74], [-0.015, -0.14, cover_z + 0.02])
        self.barrier([-0.14, -0.02, 0.74], [-0.015, -0.01, cover_z + 0.02])
        self.finish_scene()

    def native_success(self):
        return bool(place_shoe.check_success(self))

    def target_region(self):
        return bool(np.all(np.abs(self.shoe.get_pose().p[:2] - [0, -0.08]) < [0.035, 0.018]))

    def play_once(self, direct=False):
        arm = ArmTag("left" if self.shoe.get_pose().p[0] < 0 else "right")
        if direct:
            self.subject.config["contact_points_pose"] = deepcopy(self.native_contacts)
        self.move(self.grasp_actor(self.shoe, arm_tag=arm, pre_grasp_dis=0.10))
        self.move(self.move_by_displacement(arm, z=0.10))
        target = self.target_block.get_functional_point(0, "pose")
        wrist = self.get_place_pose(
            self.shoe, arm, target, functional_point_id=0, pre_dis=0.02, constrain="align"
        )
        outside = np.asarray(wrist).copy()
        outside[0] += 0.20
        self.move(self.move_to_pose(arm, outside))
        wrist = self.get_place_pose(
            self.shoe, arm, target, functional_point_id=0, pre_dis=0.02, constrain="align"
        )
        self.move(self.move_to_pose(arm, wrist))
        self.move(self.open_gripper(arm))
        self.move(self.move_by_displacement(arm, z=0.12))
        return self.info


TASK_CLASSES = {"Motion_place_phone_stand": MotionPhone, "Motion_place_shoe": MotionShoe}
