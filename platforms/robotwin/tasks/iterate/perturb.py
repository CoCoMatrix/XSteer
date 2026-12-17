"""Evaluator-side, one-shot perturbations for five upstream Standard tasks."""

from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Pulse:
    actor: str
    stable_ticks: int
    duration_ticks: int
    force_newtons: tuple = (0.0, 0.0, 0.0)
    hinge_nm: float = 0.0
    open_gripper: bool = False
    coaster_shift_m: float = 0.0


VERSION = "pilot-5"
PULSES = {
    "place_empty_cup": Pulse("cup", 2, 8, (0.0, 0.35, 0.0)),
    "move_stapler_pad": Pulse("stapler", 5, 12, (0.0, 0.0, -3.0)),
    "stack_blocks_three": Pulse("block2", 4, 10, (0.25, 0.0, 0.0)),
    "handover_block": Pulse("box", 2, 10, (0.0, -12.0, -3.0)),
    "open_microwave": Pulse("microwave", 2, 6, hinge_nm=-2.2),
}


class Perturbation:
    def __init__(self, env, task, enabled=True, *, spec=None):
        self.env = env
        self.task = task
        self.enabled = enabled
        self.spec = spec or PULSES[task]
        self.target = getattr(env, self.spec.actor)
        self.tick = self.streak = self.applied = 0
        self.trigger = None
        self.samples = []
        if self.spec.hinge_nm:
            self.joint = self.target.actor.get_active_joints()[0]
        else:
            from sapien.physx import PhysxRigidDynamicComponent

            self.body = self.target.actor.find_component_by_type(PhysxRigidDynamicComponent)
            self.initial_xyz = self.target.get_pose().p.copy()
            self.touched = False
            self.donor = None
            self.shared_hold = False
            self.fingers = {}
            for arm in ("left", "right"):
                joints = getattr(env.robot, arm + "_gripper")
                names = set(getattr(env.robot, arm + "_fix_gripper_name"))
                names.update(joint.child_link.name for joint, *_ in joints)
                self.fingers[arm] = names

    def measure(self):
        if self.spec.hinge_nm:
            q = float(self.target.get_qpos()[0])
            fraction = q / float(self.target.get_qlimits()[0, 1])
            return 0.25 <= fraction < 0.6, {"opening_fraction": fraction}

        p = self.target.get_pose().p
        touching = set()
        for contact in self.env.scene.get_contacts():
            a, b = (body.entity for body in contact.bodies)
            if a == self.target.actor:
                touching.add(b)
            elif b == self.target.actor:
                touching.add(a)
        names = {entity.name for entity in touching}
        arms = [arm for arm, fingers in self.fingers.items() if fingers & names]
        state = {"xyz": p.tolist(), "grippers": arms}
        if self.spec.coaster_shift_m:
            coaster = self.env.coaster.get_pose().p
            state["coaster_xyz"] = coaster.tolist()
            ready = (
                bool(arms)
                and p[2] > self.initial_xyz[2] + 0.035
                and np.linalg.norm(p[:2] - coaster[:2]) > 0.10
            )
        elif self.task == "place_empty_cup":
            distance = min(
                np.linalg.norm(p - np.asarray(pose()[:3]))
                for pose in (self.env.robot.get_left_tcp_pose, self.env.robot.get_right_tcp_pose)
            )
            state["distance_m"] = float(distance)
            self.touched |= bool(arms)
            ready = (
                distance < 0.17 and not self.touched and np.linalg.norm(p - self.initial_xyz) < 0.01
            )
        elif self.task == "move_stapler_pad":
            ready = bool(arms) and p[2] > self.initial_xyz[2] + 0.035
        elif self.task == "stack_blocks_three":
            offset = p - self.env.block1.get_pose().p
            state["offset_from_base_m"] = offset.tolist()
            ready = (
                not arms
                and self.env.block1.actor in touching
                and self.env.block3.actor not in touching
                and np.linalg.norm(offset[:2]) < 0.025
                and abs(offset[2] - 0.05) < 0.01
            )
        else:
            if self.donor is None and len(arms) == 1:
                self.donor = arms[0]
            self.shared_hold |= len(arms) == 2
            ready = self.shared_hold and len(arms) == 1 and self.donor not in arms
        return ready, state

    def advance(self, step):
        ready, state = self.measure()
        self.tick += 1
        if self.trigger is None:
            self.streak = self.streak + 1 if ready else 0
            if self.streak >= self.spec.stable_ticks:
                self.trigger = self.tick
                if self.spec.open_gripper:
                    self.holding_arm = state["grippers"][0]
                if self.spec.coaster_shift_m:
                    self.coaster_start = self.env.coaster.get_pose()
        if self.trigger is None:
            step()
            return
        age = self.tick - self.trigger
        if age in (0, self.spec.duration_ticks, self.spec.duration_ticks + 50):
            self.samples.append({"before_tick": self.tick, **state})
        if self.enabled and age < self.spec.duration_ticks:
            if self.spec.open_gripper:
                # Override only this simulation step. Restore the commanded drives even
                # when the arm is holding a target across multiple physics substeps.
                robot = self.env.robot
                joints = getattr(robot, self.holding_arm + "_gripper")
                old = [
                    (joint, joint.drive_target.copy(), joint.drive_velocity_target.copy())
                    for joint, *_ in joints
                ]
                attr = self.holding_arm + "_gripper_val"
                requested = getattr(robot, attr)
                robot.set_gripper(1.0, self.holding_arm, gripper_eps=1)
                try:
                    step()
                finally:
                    for joint, pos, vel in old:
                        joint.set_drive_target(pos)
                        joint.set_drive_velocity_target(vel)
                    setattr(robot, attr, requested)
                self.applied += 1
                return
            if self.spec.coaster_shift_m:
                from sapien import Pose

                pos = self.coaster_start.p.copy()
                pos[1] += self.spec.coaster_shift_m * (age + 1) / self.spec.duration_ticks
                self.env.coaster.actor.set_pose(Pose(pos, self.coaster_start.q))
            elif self.spec.hinge_nm:
                # SAPIEN uses the joint-frame X axis for revolute joints.
                axis = self.joint.global_pose.to_transformation_matrix()[:3, 0]
                self.joint.child_link.add_force_torque(np.zeros(3), axis * self.spec.hinge_nm)
            else:
                self.body.add_force_torque(self.spec.force_newtons, np.zeros(3))
            step()
            self.applied += 1
        else:
            step()

    @contextmanager
    def attached(self):
        scene = self.env.scene
        step = scene.step
        scene.step = lambda: self.advance(step)
        try:
            yield self
        finally:
            scene.step = step
