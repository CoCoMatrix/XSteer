"""Drawer Motion candidate with the native articulated drawer and opening skill."""

import numpy as np
import sapien
import transforms3d as t3d
from envs.put_object_cabinet import put_object_cabinet
from envs.utils import ArmTag, create_actor

from .geometry import bounds, world_vertices
from .motion import MotionMixin


class MotionDrawer(MotionMixin, put_object_cabinet):
    """Mother task: put_object_cabinet.
    Change: a divider blocks the direct carry without covering the drawer handle.
    Success: native placement, an open drawer, supported release and clear passage.
    """

    def load_actors(self):
        super().load_actors()
        # Keep the handle in the shared pulling workspace. The mother task's
        # wider lateral randomization can make the opposite arm's pull fail
        # before transport starts; every control uses this same fixture rule.
        cabinet_pose = self.cabinet.get_pose()
        cabinet_position = cabinet_pose.p.copy()
        cabinet_position[0] = self.layout_rng.uniform(-0.003, 0.003)
        self.cabinet.actor.set_root_pose(sapien.Pose(cabinet_position, cabinet_pose.q))
        self.scene.remove_entity(self.object.actor)
        side = -1 if self.variant == "left" else 1
        self.selected_modelname, self.selected_model_id = "073_rubikscube", 0
        self.object = self.subject = create_actor(
            self,
            sapien.Pose([side * 0.24, -0.26, 0.74], [0.707, 0.707, 0, 0]),
            self.selected_modelname,
            model_id=0,
            convex=True,
        )
        self.subject.set_mass(0.01)
        self.destination = self.cabinet
        self.arm_tag = ArmTag("left" if side < 0 else "right")
        self.origin_z = self.subject.get_pose().p[2]
        self.obstacles = []
        low, high = (-0.15, -0.10) if side < 0 else (0.10, 0.15)
        self.barrier([low, -0.15, 0.735], [high, -0.125, 1.8])
        self.crossing_plane = (1, -0.1375)
        self.passage = (0, low if side < 0 else high, side)
        self.finish_scene()

    def native_success(self):
        return bool(put_object_cabinet.check_success(self))

    def motion_support_ids(self):
        return {self.cabinet.link_dict["link_1"].entity.per_scene_id}

    def target_region(self):
        # Inner faces of pinned 46653 at its official 0.27 scale: original-23/24
        # sides, original-26 back, original-25 front, original-21 floor.
        low = np.array([-0.098827, -0.198679, -0.097787])
        high = np.array([0.098205, -0.097761, 0.099245])
        transform = self.cabinet.link_dict["link_1"].get_pose().to_transformation_matrix()
        points = (world_vertices(self.subject) - transform[:3, 3]) @ transform[:3, :3]
        opened = float(self.cabinet.get_qpos()[0]) > 0.10
        return opened and bool(np.all(points >= low - 0.002) and np.all(points <= high + 0.002))

    def play_once(self, direct=False):
        arm = self.arm_tag
        self.origin_z = self.subject.get_pose().p[2]
        self.move(self.checked_grasp(self.subject, arm, pre_dis=0.08, contact_ids=[0, 1, 2, 3]))
        self.move(self.move_by_displacement(arm, z=0.10))
        pose = np.asarray(self.get_arm_pose(arm))
        rotation = t3d.axangles.axangle2mat(
            [0, 1, 0], -np.pi / 3 if self.variant == "left" else np.pi / 3
        )
        center = self.subject.get_pose().p
        pose[:3] = center + rotation @ (pose[:3] - center)
        pose[3:] = t3d.quaternions.mat2quat(rotation @ t3d.quaternions.quat2mat(pose[3:]))
        self.move(self.move_to_pose(arm, pose))
        self.move(self.grasp_actor(self.cabinet, arm_tag=arm.opposite, pre_grasp_dis=0.05))
        # Retain the mother task's four 4 cm pulls.
        for _ in range(4):
            self.evidence.events.append(
                dict(
                    step=self.evidence.steps,
                    event="drawer_pull",
                    qpos=self.cabinet.get_qpos().tolist(),
                    wrist=self.get_arm_pose(arm.opposite),
                )
            )
            self.move(self.move_by_displacement(arm.opposite, y=-0.04))
        p = self.subject.get_pose().p.copy()
        drawer = self.cabinet.link_dict["link_1"].get_pose().to_transformation_matrix()
        side_top = (drawer @ [0, -0.097761, 0, 1])[2]
        p[2] = side_top + 0.025 + (self.subject.get_pose().p[2] - bounds(self.subject)[0][2])
        self.move_subject(arm, p)
        if not direct:
            low, high = bounds(self.subject)
            # The source is already outside the divider; do not fold the wrist
            # back toward its inner workspace before crossing the corner.
            p[0] = (
                min(p[0], self.passage[1] - (high[0] - p[0]) - 0.025)
                if self.variant == "left"
                else max(p[0], self.passage[1] + (p[0] - low[0]) + 0.025)
            )
            self.move_subject(arm, p)
            low, _ = bounds(self.subject)
            # Turn just beyond the divider corner. Moving all the way to the
            # drawer's Y coordinate while still lateral exceeds the arm's reach.
            p[1] = self.crossing_plane[1] + 0.0125 + (self.subject.get_pose().p[1] - low[1]) + 0.02
            self.move_subject(arm, p)
        target = np.asarray(self.cabinet.get_functional_point(0))[:3]
        self.evidence.events.append(
            dict(
                step=self.evidence.steps,
                event="drawer_opened",
                target=target.tolist(),
                qpos=self.cabinet.get_qpos().tolist(),
            )
        )
        p = self.subject.get_pose().p.copy()
        p[:2] = target[:2]
        p[0] += -0.03 if self.variant == "left" else 0.03
        self.move_subject(arm, p)
        # Lower through the opening before releasing. A high release lets the
        # slanted fingers push this light cube across the drawer while it falls.
        drawer = self.cabinet.link_dict["link_1"].get_pose().to_transformation_matrix()
        floor = (drawer @ [0, -0.198679, 0, 1])[2]
        p[2] = floor + 0.003 + (self.subject.get_pose().p[2] - bounds(self.subject)[0][2])
        self.move_subject(arm, p)
        self.move(self.open_gripper(arm))
        self.move(
            self.move_by_displacement(arm, x=-0.06 if self.variant == "left" else 0.06, z=0.025)
        )
        self.move(self.open_gripper(arm.opposite))
        return self.info


TASK_CLASSES = {"Motion_put_object_cabinet": MotionDrawer}
