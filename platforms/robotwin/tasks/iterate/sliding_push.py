"""One robot push followed by observable free sliding on a friction-controlled lane."""

import numpy as np
import sapien
from envs.utils.actor_utils import Actor

from .common import ExecutionTask
from .execution_params import execution_params


class SlidingPush(ExecutionTask):
    """Mother task: Base_Task (new single-push sliding task).
    Change: vary actual puck/lane friction; preserve the initial scene on retry.
    Success: one push, at least 5 cm of free glide, then a stable stop inside the goal.
    """

    report_final_success = True

    def setup_demo(
        self, condition="changed", nominal_friction=0.085, changed_friction=None, **kwargs
    ):
        if condition not in ("nominal", "changed"):
            raise ValueError(condition)
        self.condition = condition
        if changed_friction is None:
            changed_friction = execution_params("E4", condition, kwargs.get("seed", 0))["friction"]
        self.friction = changed_friction if condition == "changed" else nominal_friction
        self.push_count = 0
        self.settled_miss_ticks = 0
        self.physics_steps = 0
        self.last_contact_step = -10000
        self.release_position = None
        self.in_robot_contact = False
        self._init_task_env_(**kwargs)

    def load_actors(self):
        material = sapien.physx.PhysxMaterial(self.friction, self.friction, 0.0)
        builder = self.scene.create_actor_builder()
        builder.add_box_collision(half_size=[0.34, 0.105, 0.008], material=material)
        builder.add_box_visual(
            half_size=[0.34, 0.105, 0.008],
            material=sapien.render.RenderMaterial(base_color=[0.6, 0.75, 0.82, 1]),
        )
        builder.set_initial_pose(sapien.Pose([0, -0.04, 0.748 + self.table_z_bias]))
        self.lane = Actor(builder.build_static(name="sliding_lane"), {})
        builder = self.scene.create_actor_builder()
        orientation = sapien.Pose(q=[0.70710678, 0, -0.70710678, 0])
        builder.add_cylinder_collision(
            pose=orientation, radius=0.025, half_length=0.012, material=material, density=500
        )
        builder.add_cylinder_visual(
            pose=orientation,
            radius=0.025,
            half_length=0.012,
            material=sapien.render.RenderMaterial(base_color=[0.9, 0.4, 0.1, 1]),
        )
        jitter = np.random.uniform(-0.002, 0.002, 2)
        builder.set_initial_pose(
            sapien.Pose([-0.22 + jitter[0], -0.04 + jitter[1], 0.77 + self.table_z_bias])
        )
        self.puck = Actor(
            builder.build(name="puck"),
            {"center": [0, 0, 0], "extents": [0.05, 0.05, 0.024], "scale": [1, 1, 1]},
            mass=0.04,
        )
        self.goal_center = np.array([0.05, -0.04]) + np.random.uniform(-0.003, 0.003, 2)
        self.goal_half = np.array([0.055, 0.065])
        builder = self.scene.create_actor_builder()
        for axis in (0, 1):
            for sign in (-1, 1):
                position = np.r_[self.goal_center, 0.757 + self.table_z_bias]
                position[axis] += sign * self.goal_half[axis]
                half = [self.goal_half[0], self.goal_half[1], 0.0005]
                half[axis] = 0.001
                builder.add_box_visual(
                    pose=sapien.Pose(position),
                    half_size=half,
                    material=sapien.render.RenderMaterial(base_color=[0.05, 0.7, 0.2, 1]),
                )
        self.goal = Actor(builder.build_static(name="goal_outline"), {})
        if self.cluttered_table:
            self.prohibited_area.append([-0.35, -0.17, 0.35, 0.09])
        self.dynamic_objects = {"puck": self.puck}
        self.scene_objects = {**self.dynamic_objects, "lane": self.lane, "goal": self.goal}

    def after_step(self):
        self.physics_steps += 1
        self.in_robot_contact = self.robot_touching("puck")
        if self.in_robot_contact:
            if self.physics_steps - self.last_contact_step > 25:
                self.push_count += 1
            self.last_contact_step = self.physics_steps
            self.release_position = self.puck.get_pose().p.copy()
        super().after_step()

    def unrecoverable(self):
        return (
            self.push_count > 1 or getattr(self, "pending_failure", None) == "stopped_outside_goal"
        )

    def execution_event(self, r):
        stopped = (
            self.push_count and self.physics_steps - self.last_contact_step > 25 and r["stationary"]
        )
        self.settled_miss_ticks = (
            self.settled_miss_ticks + 1 if stopped and not r["inside_goal"] else 0
        )
        if self.push_count > 1:
            return "multiple_pushes", False
        return "stopped_outside_goal" if self.settled_miss_ticks >= 250 else None, all(r.values())

    def _rubric(self):
        p = self.puck.get_pose().p
        free_distance = (
            0
            if self.release_position is None
            else float(np.linalg.norm(p[:2] - self.release_position[:2]))
        )
        return {
            "inside_goal": bool(np.all(np.abs(p[:2] - self.goal_center) + 0.025 < self.goal_half)),
            "exactly_one_push": self.push_count == 1,
            "free_glide": bool(
                free_distance >= 0.05 and self.physics_steps - self.last_contact_step > 25
            ),
            "released": not self.in_robot_contact,
            "supported": bool(self.check_actors_contact("puck", "sliding_lane")),
            "stationary": self.stationary("puck"),
        }

    def get_task_state(self):
        return {
            **super().get_task_state(),
            "push_count": self.push_count,
            "settled_miss_ticks": self.settled_miss_ticks,
            "physics_steps": self.physics_steps,
            "last_contact_step": self.last_contact_step,
            "release_position": None
            if self.release_position is None
            else self.release_position.tolist(),
            "in_robot_contact": self.in_robot_contact,
        }

    def set_task_state(self, state):
        super().set_task_state(state)
        self.settled_miss_ticks = state.get("settled_miss_ticks", 0)
        for name in ("push_count", "physics_steps", "last_contact_step", "in_robot_contact"):
            setattr(self, name, state[name])
        self.release_position = (
            None if state["release_position"] is None else np.asarray(state["release_position"])
        )
