"""Motion-only contact and trajectory evidence, sampled on every physics step."""

from collections import deque

import numpy as np

from .checkers import Evidence
from .geometry import bounds


def entity_ids(actor):
    if hasattr(actor.actor, "get_links"):
        return {link.entity.per_scene_id for link in actor.actor.get_links()}
    return {actor.actor.per_scene_id}


class MotionEvidence(Evidence):
    def __init__(self, env):
        super().__init__(env)
        self.obstacle_hits = []
        self.grasped = False
        self.route_passed = False
        self.supported = False
        self.stable = deque(maxlen=125)
        self.last_subject = env.subject.get_pose().p.copy()
        self.grasp_region_ok = True
        self.early_release = False
        self.insertion_seen = False
        self.grasp_count = 0
        self.grasp_gap = 0
        self.was_held = False
        self.contact_local = []
        self.grasp_arms = set()
        self.touch_arms = set()
        self.inactive_moved = False
        self.robot_ids = {
            link.entity.per_scene_id
            for arm in ("left", "right")
            for link in getattr(env.robot, arm + "_entity").get_links()
        }

    def sample(self):
        super().sample()
        env = self.env
        subject_ids = entity_ids(env.subject)
        obstacle_ids = {o.actor.per_scene_id for o in env.obstacles}
        supports = env.motion_support_ids()
        finger_contacts = set()
        local_points = []
        self.supported = False
        for contact in env.scene.get_contacts():
            ids = {b.entity.per_scene_id for b in contact.bodies}
            active = [p for p in contact.points if np.linalg.norm(p.impulse) > 1e-7]
            if not active:
                continue
            if ids & obstacle_ids and (ids & subject_ids or ids & self.robot_ids):
                if not self.obstacle_hits:
                    self.obstacle_hits.append(
                        dict(step=self.steps, bodies=[b.entity.name for b in contact.bodies])
                    )
            if ids & subject_ids:
                finger_contacts.update(ids - subject_ids)
                if any(ids & group for groups in self.fingers.values() for group in groups):
                    transform = env.subject.get_pose().to_transformation_matrix()
                    local_points.extend(
                        (point.position - transform[:3, 3]) @ transform[:3, :3] for point in active
                    )
                if ids & supports and any(abs(p.normal[2]) > 0.5 for p in active):
                    self.supported = True
        held = any(
            all(group & finger_contacts for group in groups) for groups in self.fingers.values()
        )
        for arm, groups in self.fingers.items():
            if any(group & finger_contacts for group in groups):
                self.touch_arms.add(arm)
            if all(group & finger_contacts for group in groups):
                self.grasp_arms.add(arm)
        if held and not self.grasped:
            self.events.append(dict(step=self.steps, event="physical_grasp"))
        self.grasped |= held
        if held:
            if not self.was_held and self.grasp_gap >= 25:
                self.grasp_count += 1
            if self.grasp_count == 0:
                self.grasp_count = 1
            self.was_held = True
            self.grasp_gap = 0
            if hasattr(env, "grasp_region"):
                valid = bool(local_points) and all(
                    env.grasp_region(point) for point in local_points
                )
                self.grasp_region_ok &= valid
                if not self.contact_local:
                    self.contact_local = [point.tolist() for point in local_points]
        else:
            self.grasp_gap += 1
            if self.grasp_gap >= 25:
                self.was_held = False
        p = env.subject.get_pose().p
        axis, plane = getattr(env, "crossing_plane", (0, float("inf")))
        if held and (self.last_subject[axis] - plane) * (p[axis] - plane) <= 0:
            low, high = bounds(env.subject)
            route_axis, edge, direction = env.passage
            clear = low[route_axis] > edge if direction > 0 else high[route_axis] < edge
            if clear and not self.route_passed:
                self.route_passed = True
                self.events.append(
                    dict(step=self.steps, event="open_passage_crossed", object_pose=p.tolist())
                )
        self.last_subject = p.copy()
        if hasattr(env, "inactive_origin"):
            from envs.utils import ArmTag

            inactive = np.asarray(env.get_arm_pose(ArmTag(env.variant).opposite))
            self.inactive_moved |= np.linalg.norm(inactive[:3] - env.inactive_origin[:3]) > 0.005
            self.inactive_moved |= abs(inactive[3:] @ env.inactive_origin[3:]) < np.cos(
                np.deg2rad(2) / 2
            )
        if hasattr(env, "sample_tool"):
            env.sample_tool()
        released = env.robot.is_left_gripper_open() and env.robot.is_right_gripper_open()
        if hasattr(env, "insertion_complete"):
            self.insertion_seen |= held and env.insertion_complete()
            if self.grasped and released:
                self.early_release |= not self.insertion_seen
        if self.supported and released and env.native_success() and env.target_region():
            self.stable.append(np.r_[p, env.subject.get_pose().q])
        else:
            self.stable.clear()

    def settled(self):
        if len(self.stable) != self.stable.maxlen:
            return False
        samples = np.asarray(self.stable)
        return bool(
            np.max(np.linalg.norm(samples[:, :3] - samples[-1, :3], axis=1)) < 0.006
            and np.min(np.abs(samples[:, 3:] @ samples[-1, 3:])) > np.cos(np.deg2rad(3) / 2)
        )
