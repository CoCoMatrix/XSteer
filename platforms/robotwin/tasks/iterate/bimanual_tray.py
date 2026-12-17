"""Rigid tray with two physical handles and independently positioned grasp surfaces."""

import numpy as np
import sapien
from envs.utils.actor_utils import Actor

from . import uses_revised_e_eval
from .common import ExecutionTask, primitive_box
from .execution_params import execution_params


class BimanualTray(ExecutionTask):
    report_final_success = True

    def setup_demo(self, condition="changed", **kwargs):
        self.condition = condition
        params = execution_params("E9", condition, kwargs.get("seed", 0))
        self.handle_heights = {
            arm: 0.085 - (params["handle_delta"] if arm == params["lowered_side"] else 0)
            for arm in ("left", "right")
        }
        self._init_task_env_(**kwargs)

    def load_actors(self):
        builder = self.scene.create_actor_builder()
        parts = [([0, 0, 0], [0.118, 0.065, 0.005])]
        handle_bars = {}
        for sign, arm in ((-1, "left"), (1, "right")):
            x = sign * 0.113
            h = self.handle_heights[arm]
            for y in (-0.036, 0.036):
                parts.append(([x, y, h / 2], [0.006, 0.005, h / 2]))
            handle_bars[arm] = len(parts)
            parts.append(([x, 0, h], [0.007, 0.041, 0.007]))
        for position, half in parts:
            pose = sapien.Pose(position)
            builder.add_box_collision(pose=pose, half_size=half, density=450)
            builder.add_box_visual(
                pose=pose,
                half_size=half,
                material=sapien.render.RenderMaterial(base_color=[0.7, 0.48, 0.22, 1]),
            )
        xy = np.array([0.0, -0.12]) + np.random.uniform(-0.005, 0.005, 2)
        builder.set_initial_pose(sapien.Pose([*xy, 0.748]))
        self.tray = Actor(builder.build(name="tray"), {}, mass=0.12)
        body = self.tray.actor.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
        self.handle_bars = {arm: body.collision_shapes[i] for arm, i in handle_bars.items()}
        body.linear_damping = 1.0
        body.angular_damping = 3.0
        self.target = np.array([0.0, -0.025]) + np.random.uniform(-0.005, 0.005, 2)
        self.pad = primitive_box(
            self,
            "target_pad",
            [*self.target, 0.741],
            [0.14, 0.075, 0.001],
            [0.2, 0.6, 0.25],
            static=True,
        )
        self.dynamic_objects = {"tray": self.tray}
        self.scene_objects = {"tray": self.tray, "target_pad": self.pad}

    def execution_event(self, r):
        closed = self.robot.is_left_gripper_close() and self.robot.is_right_gripper_close()
        unstable = closed and r["lifted"] and not (r["level"] and r["both_grasping"])
        return "unstable_lift" if unstable else None, r["lifted"] and r["level"] and r[
            "both_grasping"
        ]

    def grasping_handle(self, arm, prefix):
        if not getattr(self.robot, f"is_{arm}_gripper_close")():
            return False
        fingers = set()
        for contact in self.scene.get_contacts():
            if self.handle_bars[arm] in contact.shapes and self.touching(contact):
                fingers.update(body.entity.name for body in contact.bodies)
        return {f"{prefix}_link7", f"{prefix}_link8"} <= fingers

    def _rubric(self):
        pose = self.tray.get_pose()
        tolerance = 0.004 if uses_revised_e_eval(self) else 0.0
        return {
            "over_target": bool(np.linalg.norm(pose.p[:2] - self.target) < 0.018 + tolerance),
            "lifted": bool(pose.p[2] > 0.80 - tolerance),
            "level": bool(pose.to_transformation_matrix()[2, 2] > np.cos(np.deg2rad(8))),
            "both_grasping": all(
                self.grasping_handle(arm, prefix)
                for arm, prefix in (("left", "fl"), ("right", "fr"))
            ),
            "stationary": self.stationary("tray"),
        }
