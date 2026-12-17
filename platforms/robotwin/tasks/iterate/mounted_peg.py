"""Grasp and insert a free rigid workpiece with a centered or eccentric shaft."""

import numpy as np
import sapien
from envs.utils.actor_utils import Actor

from .common import ExecutionTask
from .execution_params import execution_params


class MountedPeg(ExecutionTask):
    """A gray handle and a yellow shaft share a single dynamic rigid body."""

    shaft_half = 0.009
    corner_signs = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]])
    shaft_length = 0.075
    aperture_half = 0.013
    required_depth = 0.04
    maximum_depth = 0.079

    report_final_success = True

    def setup_demo(self, condition="changed", mount_offset=None, **kwargs):
        params = execution_params("E1", condition, kwargs.get("seed", 0))
        offset = np.asarray(params["mount_offset"] if mount_offset is None else mount_offset)
        if offset.ndim == 0:
            offset = np.array([offset, 0.0])
        if offset.shape != (2,) or not np.linalg.norm(offset) <= 0.016:
            raise ValueError("Shaft must fit on the handle and clear the pickup cradle")
        self.mount_offset = offset if condition == "changed" else np.zeros(2)
        self.condition = condition
        self.rim_contact = self.lifted = False
        self.hold_anchor = None
        self._init_task_env_(**kwargs)

    def load_actors(self):
        table = 0.74 + self.table_z_bias
        self.rest_z = table + 0.105 + (self.shaft_length - 0.075)
        pickup = np.array([-0.18, -0.22, self.rest_z])
        builder = self.scene.create_actor_builder()
        for position, half, color in (
            ([0, 0, 0], [0.030, 0.034, 0.020], [0.30, 0.32, 0.35, 1]),
            (
                [*self.mount_offset, -0.020 - self.shaft_length / 2],
                [self.shaft_half, self.shaft_half, self.shaft_length / 2],
                [0.95, 0.65, 0.12, 1],
            ),
        ):
            pose = sapien.Pose(position)
            builder.add_box_collision(pose=pose, half_size=half)
            builder.add_box_visual(
                pose=pose, half_size=half, material=sapien.render.RenderMaterial(base_color=color)
            )
        builder.set_initial_pose(sapien.Pose(pickup))
        self.peg = Actor(builder.build(name="workpiece"), {}, mass=0.065)
        body = self.peg.actor.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
        body.solver_position_iterations = 32
        body.solver_velocity_iterations = 8
        # Two ledges support the handle while leaving space for the downward shaft.
        cradle = self.scene.create_actor_builder()
        for sign in (-1, 1):
            ledge_half = (self.rest_z - table - 0.020) / 2
            pose = sapien.Pose([0, sign * 0.032, ledge_half])
            half = [0.023, 0.005, ledge_half]
            cradle.add_box_collision(pose=pose, half_size=half)
            cradle.add_box_visual(
                pose=pose,
                half_size=half,
                material=sapien.render.RenderMaterial(base_color=[0.45, 0.32, 0.22, 1]),
            )
        cradle.set_initial_pose(sapien.Pose([*pickup[:2], table]))
        cradle.build_static(name="pickup_cradle")
        xy = np.random.uniform([-0.21, -0.088], [-0.11, -0.025])
        self.hole_center = np.array([*xy, table + 0.046])
        self.hole_half = self.aperture_half
        self.rim_z = self.hole_center[2] + 0.04
        builder = self.scene.create_actor_builder()
        material = sapien.render.RenderMaterial(base_color=[0.25, 0.55, 0.8, 1])
        # Four separate walls around a 26 mm square opening, plus the base.
        width = 0.06
        half_wall = (width - self.hole_half) / 2
        offset = (width + self.hole_half) / 2
        parts = [([0, 0, -0.043], [width, width, 0.003])]
        for sign in (-1, 1):
            parts.extend(
                [
                    ([sign * offset, 0, 0], [half_wall, width, 0.04]),
                    ([0, sign * offset, 0], [self.hole_half, half_wall, 0.04]),
                ]
            )
        for position, half in parts:
            builder.add_box_collision(pose=sapien.Pose(position), half_size=half)
            builder.add_box_visual(pose=sapien.Pose(position), half_size=half, material=material)
        builder.set_initial_pose(sapien.Pose(self.hole_center))
        self.socket = Actor(builder.build_static(name="socket"), {})
        if self.cluttered_table:
            self.add_prohibit_area(self.peg, padding=0.04)
            self.add_prohibit_area(self.socket, padding=0.05)
        self.dynamic_objects = {"workpiece": self.peg}
        self.scene_objects = {"peg": self.peg, "socket": self.socket}

    def tip_position(self):
        return (
            self.peg.get_pose() * sapien.Pose([*self.mount_offset, -0.020 - self.shaft_length])
        ).p

    def held(self):
        return any(
            all(self.check_actors_contact("workpiece", f"{side}_link{i}") for i in (7, 8))
            for side in ("fl", "fr")
        )

    def execution_event(self, r):
        blocked = (
            r["held"]
            and r["lifted"]
            and not r["aligned_with_opening"]
            and self.check_actors_contact("workpiece", "socket")
        )
        return "rim_contact" if blocked else None, r["aligned_with_opening"] and r["inserted_depth"]

    def within_hold_tolerance(self):
        # Measure the actual workpiece pose throughout the hold. Contact solver
        # velocity impulses can be nonzero even when the integrated pose is steady.
        if self.hold_anchor is None:
            return False
        position, quat = self.hold_anchor
        pose = self.peg.get_pose()
        return bool(
            np.linalg.norm(pose.p - position) <= 0.001
            and abs(np.dot(pose.q, quat)) >= np.cos(np.deg2rad(1) / 2)
        )

    def insertion_geometry(self):
        # Socket-local coordinates. The aperture and shaft both have square colliders.
        relative = (self.socket.get_pose().inv() * self.peg.get_pose()).to_transformation_matrix()
        rotation = relative[:3, :3]
        tip = relative[:3, 3] + rotation @ [*self.mount_offset, -0.020 - self.shaft_length]
        axis = rotation[:, 2]
        corners = tip + self.shaft_half * (self.corner_signs @ rotation[:, :2].T)
        depth = 0.04 - tip[2]
        if axis[2] <= 0.1:
            return depth, axis[2], float("inf"), float("inf")
        rim = corners + ((0.04 - corners[:, 2]) / axis[2])[:, None] * axis
        extent = max(np.abs(corners[:, :2]).max(), np.abs(rim[:, :2]).max())
        rim_axis = tip + axis * (depth / axis[2])
        center_offset = max(np.abs(tip[:2]).max(), np.abs(rim_axis[:2]).max())
        return float(depth), float(axis[2]), float(center_offset), float(extent)

    def _rubric(self):
        depth, vertical, center_offset, _ = self.insertion_geometry()
        return {
            "aligned_with_opening": bool(center_offset < self.hole_half - self.shaft_half),
            "inserted_depth": bool(self.required_depth <= depth <= self.maximum_depth),
            "held": self.held(),
            "lifted": self.lifted,
            "vertical": bool(vertical > 0.995),
            "stationary": self.within_hold_tolerance(),
        }

    def after_step(self):
        self.lifted |= self.held() and bool(self.peg.get_pose().p[2] > self.rest_z + 0.035)
        if not getattr(self, "success_ticks", 0) or not self.within_hold_tolerance():
            self.success_ticks = 0
            pose = self.peg.get_pose()
            self.hold_anchor = (pose.p.copy(), pose.q.copy())
        super().after_step()
        self.rim_contact |= getattr(self, "pending_failure", None) == "rim_contact"

    def get_task_state(self):
        return {
            **super().get_task_state(),
            "rim_contact": self.rim_contact,
            "lifted": self.lifted,
            "hold_anchor": self.hold_anchor,
        }

    def set_task_state(self, state):
        super().set_task_state(state)
        self.hold_anchor = state["hold_anchor"]
        self.lifted = state["lifted"]
        self.rim_contact = state["rim_contact"]


class LongShaftInsertion(MountedPeg):
    """Longer free shaft, tighter square socket and seed-specific off-centre mounting."""

    shaft_length = 0.100
    aperture_half = 0.0115
    required_depth = 0.057
    # The socket floor is 80 mm below the rim. Allow 1 mm of solver tolerance.
    maximum_depth = 0.081
