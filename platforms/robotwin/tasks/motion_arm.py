"""Arm-selection Motion candidates with physical guards in the scene."""

import numpy as np
import sapien
from envs.stamp_seal import stamp_seal
from envs.turn_switch import turn_switch
from envs.utils import ArmTag, create_actor, create_box, create_visual_box

from .geometry import bounds, upright
from .motion import MotionMixin


class MotionSeal(MotionMixin, stamp_seal):
    """Mother task: stamp_seal.
    Change: a fixed guard obstructs the near arm while preserving the seal and its target.
    Success: native square placement, released support and the opposite arm's real grasp.
    """

    def load_actors(self):
        side = -1 if self.variant == "right" else 1
        self.seal_id = 0
        self.seal = self.subject = create_actor(
            self,
            sapien.Pose([side * 0.055, 0.05, 0.74], [0.5, 0.5, 0.5, 0.5]),
            "100_seal",
            model_id=0,
            convex=True,
        )
        self.seal.set_mass(0.05)
        self.target = create_visual_box(
            self,
            sapien.Pose([side * 0.065, -0.05, 0.74]),
            [0.035, 0.035, 0.0005],
            color=[0, 0, 1],
            name="seal_target",
        )
        from envs.utils.actor_utils import Actor

        self.target = Actor(self.target, {"scale": [1, 1, 1]})
        self.destination = self.target
        self.target_pose = self.target.get_pose()
        self.obstacles = []
        center = side * 0.235
        self.barrier([center - 0.015, -0.12, 0.735], [center + 0.015, 0.18, 1.5])
        self.finish_scene()

    def native_success(self):
        return bool(stamp_seal.check_success(self))

    def target_region(self):
        return bool(
            np.all(np.abs(self.seal.get_pose().p[:2] - self.target.get_pose().p[:2]) < 0.01)
        )

    def success_rubric(self, condition=None):
        e = self.evidence
        return dict(
            native_goal=self.native_success(),
            released=self.both_grippers_open(),
            supported=e.supported,
            upright=upright(self.seal, axis=1, max_degrees=20),
            stable=e.settled(),
            obstacle_clear=not e.obstacle_hits,
            designated_arm_grasp=e.grasp_arms == {self.variant},
        )

    def play_once(self, direct=False):
        arm = ArmTag(self.variant)
        if direct:
            arm = arm.opposite
        self.move(self.checked_grasp(self.seal, arm, pre_dis=0.04, contact_ids=[4, 5, 6, 7]))
        self.move(self.move_by_displacement(arm, z=0.025))
        # Preserve the physically acquired wrist orientation. Native auto placement
        # rotates this cross-body grasp into an unreachable pre-placement pose.
        point = self.subject.get_pose().p.copy()
        point[:2] = self.target.get_pose().p[:2]
        self.move_subject(arm, point)
        self.move(
            self.move_by_displacement(
                arm, z=float(self.target.get_pose().p[2] + 0.001 - bounds(self.subject)[0][2])
            )
        )
        self.move(self.open_gripper(arm))
        self.move(self.move_by_displacement(arm, z=0.08))
        return self.info


class MotionSwitch(MotionMixin, turn_switch):
    """Mother task: turn_switch.
    Change: a fixed three-sided guard exposes only the designated approach side.
    Success: native switch joint limit, designated contact and an immobile other arm.
    """

    def load_actors(self):
        super().load_actors()
        side = -1 if self.variant == "left" else 1
        pose = self.switch.get_pose()
        yaw = np.pi / 4 if side < 0 else 3 * np.pi / 4
        q = np.asarray([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)], dtype=np.float32)
        # For these fixed 45/135 degree rotations, round the smaller component
        # up one ULP so q.dot(q) is exactly 1 in float32. Otherwise PhysX alternates
        # two normalized representations on successive snapshot restores.
        small = 3 if side < 0 else 0
        q[small] = np.nextafter(q[small], np.float32(1))
        self.switch.actor.set_root_pose(sapien.Pose([side * 0.10, 0.04, pose.p[2]], q))
        self.subject = self.destination = self.switch
        self.obstacles = []
        p = np.asarray(self.switch.get_contact_point(0))[:3]
        # Orient the hood to the native switch face and force direction.
        rotation = np.array(
            [[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]]
        )
        if self.constraint_enabled:
            for center, size in [
                ([0.05, 0, 0.20], [0.01, 0.155, 0.28]),
                ([-0.055, -0.145, 0.20], [0.115, 0.01, 0.28]),
                ([-0.055, 0.145, 0.20], [0.115, 0.01, 0.28]),
            ]:
                self.obstacles.append(
                    create_box(
                        self,
                        sapien.Pose(p + rotation @ center, q),
                        size,
                        color=[0.75, 0.38, 0.08],
                        name=f"motion_obstacle_{len(self.obstacles)}",
                        is_static=True,
                    )
                )
                # A tinted transparent guard keeps the switch visible in the
                # unchanged head camera; its collision box remains solid.
                render = self.obstacles[-1].actor.find_component_by_type(
                    sapien.render.RenderBodyComponent
                )
                render.visibility = 0.22
        self.finish_scene()

    def setup_demo(self, **kwargs):
        super().setup_demo(**kwargs)
        self.inactive_origin = np.asarray(self.get_arm_pose(ArmTag(self.variant).opposite))

    def native_success(self):
        return bool(turn_switch.check_success(self))

    def target_region(self):
        return True

    def success_rubric(self, condition=None):
        e = self.evidence
        return dict(
            native_joint_goal=self.native_success(),
            designated_arm_contact=e.touch_arms == {self.variant},
            inactive_arm_still=not e.inactive_moved,
            obstacle_clear=not e.obstacle_hits,
        )

    def play_once(self, direct=False):
        arm = ArmTag(self.variant)
        if direct:
            arm = arm.opposite
        self.move(self.close_gripper(arm_tag=arm, pos=0))
        self.move(self.grasp_actor(self.switch, arm_tag=arm, pre_grasp_dis=0.04))
        return self.info


TASK_CLASSES = {"Motion_stamp_seal": MotionSeal, "Motion_turn_switch": MotionSwitch}
