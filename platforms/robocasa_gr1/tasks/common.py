"""Task state and diagnostic placement helpers, isolated from RoboCasa365."""

import numpy as np
from robocasa.utils import object_utils as OU

from .catalog import PROPOSALS, event_requirements
from .sequence import OrderedEvents


def pose(env, name):
    idx = env.obj_body_id[name]
    return np.r_[env.sim.data.body_xpos[idx], env.sim.data.body_xquat[idx]].copy()


def move(env, name, position, quaternion=None):
    q = env.sim.data.get_joint_qpos(env.objects[name].joints[0]).copy()
    q[:3] = position
    if quaternion is not None:
        q[3:] = quaternion
    env.sim.data.set_joint_qpos(env.objects[name].joints[0], q)
    env.sim.data.set_joint_qvel(env.objects[name].joints[0], np.zeros(6))
    env.sim.forward()


def fixture_inside(env, name, kind):
    return bool(OU.obj_inside_of(env, name, env.targets[kind], partial_check=True))


def closed(env, kind):
    return env.targets[kind].get_door_state(env=env)["door"] <= 0.005


def has_upward_contact(env, obj, fixture):
    model = env.sim.model
    object_geoms = {model.geom_name2id(name) for name in obj.contact_geoms}
    names = (fixture,) if isinstance(fixture, str) else fixture.contact_geoms
    fixture_geoms = {model.geom_name2id(name) for name in names}
    for contact in env.sim.data.contact[: env.sim.data.ncon]:
        a, b = contact.geom1, contact.geom2
        z = contact.frame[2]
        if a in fixture_geoms and b in object_geoms and z > 0.5:
            return True
        if b in fixture_geoms and a in object_geoms and z < -0.5:
            return True
    return False


class InstructionMixin:
    def get_ep_meta(self):
        from robocasa.environments.tabletop.tabletop import Tabletop

        result = Tabletop.get_ep_meta(self)
        instruction = PROPOSALS[self.spec["name"]]["instruction_" + self.variant.lower()]
        result["lang"] = instruction.split("（")[0]
        return result


class HistoryMixin(InstructionMixin):
    """Persist obstacle, hand choice, and order evidence."""

    collision_failed = False
    correct_hand = False
    wrong_hand = False
    monitor = None

    def reset_task_history(self):
        self.collision_failed = False
        self.correct_hand = False
        self.wrong_hand = False
        self.monitor = (
            OrderedEvents(event_requirements(self.spec, self.variant))
            if self.spec["split"] == "composition"
            else None
        )

    def get_task_history(self):
        return dict(
            collision_failed=self.collision_failed,
            correct_hand=self.correct_hand,
            wrong_hand=self.wrong_hand,
            monitor=self.monitor.snapshot() if self.monitor else None,
        )

    def set_task_history(self, state):
        self.collision_failed = state["collision_failed"]
        self.correct_hand = state["correct_hand"]
        self.wrong_hand = state["wrong_hand"]
        if self.monitor:
            self.monitor.restore(state["monitor"])

    def _reset_internal(self):
        super()._reset_internal()
        self.sim.forward()
        self.reset_task_history()

    def record_obstacle_contact(self):
        if getattr(self, "obstacle_geoms", ()) and not self.collision_failed:
            for contact in self.sim.data.contact[: self.sim.data.ncon]:
                a, b = (
                    self.sim.model.geom_id2name(i) or "" for i in (contact.geom1, contact.geom2)
                )
                if (
                    a in self.obstacle_geoms and b.startswith(("robot0_", "gripper0_", "obj_"))
                ) or (b in self.obstacle_geoms and a.startswith(("robot0_", "gripper0_", "obj_"))):
                    self.collision_failed = True
                    break

    def _pre_action(self, action, policy_step=False):
        self.record_obstacle_contact()
        return super()._pre_action(action, policy_step=policy_step)

    def _post_action(self, action):
        self.record_obstacle_contact()
        if getattr(self, "required_hand", None):
            self.record_grasps()
        _, done, info = super()._post_action(action)
        if self.monitor:
            self.monitor.observe(self.active_events())
        return self.reward(action), done, info

    def record_grasps(self):
        for side in ("left", "right"):
            if self._check_grasp(
                gripper=self.robots[0].gripper[side], object_geoms=self.objects["obj"]
            ):
                if side == self.required_hand:
                    self.correct_hand = True
                else:
                    self.wrong_hand = True
