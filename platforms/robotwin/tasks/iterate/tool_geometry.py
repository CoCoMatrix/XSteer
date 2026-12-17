"""Parametric hammer with a fixed gripping region and a displaced physical head."""

import numpy as np
import sapien
from envs.utils.actor_utils import Actor

from . import uses_revised_e_eval
from .common import ExecutionTask, primitive_box
from .execution_params import execution_params


class ToolGeometry(ExecutionTask):
    """Mother task: beat_block_hammer (head contact rather than simulated nailing).
    Change: move the hammer head along the handle without changing the gripping region.
    Success: a held head tap is observed, then the hammer rests released on the table.
    """

    report_final_success = True

    def setup_demo(self, condition="changed", length_delta=None, **kwargs):
        sample = execution_params("E2", condition, kwargs.get("seed", 0))
        if length_delta is None:
            length_delta = sample["length_delta"]
        if not -0.08 <= length_delta <= 0.08:
            raise ValueError("Invalid hammer geometry condition")
        self.condition = condition
        self.head_offset = 0.12 + (length_delta if condition == "changed" else 0.0)
        self.head_contact_observed = False
        self._init_task_env_(**kwargs)

    def load_actors(self):
        jitter = np.random.uniform(-0.003, 0.003, 2)
        builder = self.scene.create_actor_builder()
        # Assemble the complete collision body before building, so its inertia
        # and visual geometry both include the changed head and connecting shaft.
        parts = [
            (
                [0, (self.head_offset - 0.08) / 2, 0],
                [0.018, (self.head_offset + 0.08) / 2, 0.012],
                [0.6, 0.32, 0.1],
            ),
            ([0, self.head_offset, 0], [0.035, 0.018, 0.018], [0.45, 0.5, 0.55]),
        ]
        for position, half, color in parts:
            builder.add_box_collision(pose=sapien.Pose(position), half_size=half, density=150)
            builder.add_box_visual(
                pose=sapien.Pose(position),
                half_size=half,
                material=sapien.render.RenderMaterial(base_color=[*color, 1]),
            )
        builder.set_initial_pose(sapien.Pose([-0.22 + jitter[0], 0.015 + jitter[1], 0.76]))
        contacts = [
            [[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]],
            [[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]],
        ]
        self.hammer = Actor(
            builder.build(name="hammer"),
            {
                "center": [0, (self.head_offset - 0.062) / 2, 0],
                "extents": [0.07, self.head_offset + 0.098, 0.036],
                "scale": [1, 1, 1],
                "contact_points_pose": contacts,
            },
            mass=0.05,
        )
        self.block = primitive_box(
            self,
            "target_block",
            np.array([-0.08, -0.10, 0.77]) + np.r_[np.random.uniform(-0.005, 0.005, 2), 0],
            [0.025, 0.023, 0.03],
            [0.8, 0.2, 0.15],
            static=True,
        )
        self.dynamic_objects = {"hammer": self.hammer}
        self.scene_objects = {**self.dynamic_objects, "target_block": self.block}

    def head_point(self, nominal=False):
        return (
            self.hammer.get_pose() * sapien.Pose([0, 0.12 if nominal else self.head_offset, -0.018])
        ).p

    def before_physics_step(self):
        # Post-solver velocity can be zero or already rebounding at impact.
        body = self.hammer.actor.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
        self.impact_center = (self.hammer.get_pose() * body.cmass_local_pose).p.copy()
        self.impact_linear = body.linear_velocity.copy()
        self.impact_angular = body.angular_velocity.copy()

    def downward_top_contact(self, point):
        # The target is an upright static box with a 30 mm half-height.
        top_z = self.block.get_pose().p[2] + 0.030
        if abs(point.position[2] - top_z) > 0.001 or abs(point.normal[2]) < 0.9:
            return False
        velocity = self.impact_linear + np.cross(
            self.impact_angular, point.position - self.impact_center
        )
        return -velocity[2] > max(0.005, np.linalg.norm(velocity[:2]))

    def head_contact(self):
        body = self.hammer.actor.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
        head = body.collision_shapes[1]
        return any(
            {b.entity.name for b in contact.bodies} == {"hammer", "target_block"}
            and head in contact.shapes
            and any(
                p.separation <= 0.0005
                and np.linalg.norm(p.impulse) > 1e-6
                and (not uses_revised_e_eval(self) or self.downward_top_contact(p))
                for p in contact.points
            )
            for contact in self.scene.get_contacts()
        )

    def after_step(self):
        if not self.head_contact_observed and self.head_contact():
            self.head_contact_observed = any(
                getattr(self.robot, f"is_{arm}_gripper_close")()
                and any(self.check_actors_contact("hammer", f"{prefix}_link{i}") for i in (7, 8))
                for arm, prefix in (("left", "fl"), ("right", "fr"))
            )
        super().after_step()

    def get_task_state(self):
        return {**super().get_task_state(), "head_contact_observed": self.head_contact_observed}

    def set_task_state(self, state):
        super().set_task_state(state)
        self.head_contact_observed = state["head_contact_observed"]

    def execution_event(self, r):
        head = self.head_point()
        target = self.block.get_pose().p + [0, 0, 0.03]
        distance = np.linalg.norm(head[:2] - target[:2])
        near_tap_plane = abs(head[2] - target[2]) < 0.012
        miss = (
            self.robot.is_left_gripper_close()
            and near_tap_plane
            and 0.018 <= distance < 0.09
            and not r["head_contact_observed"]
        )
        return "missed_tap" if miss else None, r["head_contact_observed"]

    def _rubric(self):
        return {
            "head_contact_observed": self.head_contact_observed,
            "released": not self.robot_touching("hammer"),
            "supported": self.check_actors_contact("hammer", "table"),
            "stationary": self.stationary("hammer"),
        }
