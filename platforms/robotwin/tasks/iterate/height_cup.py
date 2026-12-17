"""Execution adaptation to a changed support height."""

import numpy as np
import sapien
from envs.utils import create_actor

from . import uses_revised_e_eval
from .common import ExecutionTask, primitive_box
from .execution_params import execution_params


class HeightCup(ExecutionTask):
    """Mother task: place_empty_cup.
    Change: raise or lower only the target pedestal and coaster.
    Success: the upright cup rests on the coaster, released and stationary.
    """

    report_final_success = True

    def setup_demo(self, condition="changed", height_delta=None, **kwargs):
        sample = execution_params("E3", condition, kwargs.get("seed", 0))
        if height_delta is None:
            height_delta = sample["height_delta"]
        if not -0.06 <= height_delta <= 0.06:
            raise ValueError("Use nominal/changed and a height delta in [-0.06, 0.06]")
        self.condition = condition
        self.height_delta = height_delta if condition == "changed" else 0.0
        self._init_task_env_(**kwargs)
        # Preserve native reset settling; limit contact correction during execution.
        if uses_revised_e_eval(self):
            body = self.cup.actor.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
            body.max_depenetration_velocity = 0.25
            body.solver_velocity_iterations = 4

    def load_actors(self):
        jitter = np.random.uniform(-0.005, 0.005, 2)
        self.cup = create_actor(
            self,
            sapien.Pose([-0.22 + jitter[0], -0.04 + jitter[1], 0.745], [0.5] * 4),
            modelname="021_cup",
            model_id=0,
            convex=True,
        )
        self.cup.set_name("cup")
        self.cup.set_mass(0.03)
        xy = np.array([0.02, -0.16]) + np.random.uniform(-0.005, 0.005, 2)
        height = 0.065 + self.height_delta
        self.pedestal = primitive_box(
            self,
            "pedestal",
            [*xy, 0.74 + height / 2],
            [0.075, 0.075, height / 2],
            [0.4, 0.48, 0.52],
            static=True,
        )
        self.coaster = create_actor(
            self,
            sapien.Pose([*xy, 0.742 + height], [0.5] * 4),
            modelname="019_coaster",
            model_id=0,
            convex=True,
            is_static=True,
        )
        self.coaster.set_name("coaster")
        self.dynamic_objects = {"cup": self.cup}
        self.scene_objects = {**self.dynamic_objects, "coaster": self.coaster}

    def execution_event(self, r):
        cup = self.cup.get_functional_point(0, "pose").p
        target = self.coaster.get_functional_point(0, "pose").p
        near = np.linalg.norm(cup[:2] - target[:2]) < 0.04
        # Register the opening motion while the cup is still above its support.
        # A centred drop can settle upright, which is a valid subsequent recovery.
        falling = 0.01 < self.robot.get_left_gripper_val() < 0.8 and cup[2] > target[2] + 0.018
        if near and r["supported"] and self.robot.is_left_gripper_close():
            impulse = sum(
                np.linalg.norm(point.impulse)
                for contact in self.scene.get_contacts()
                if {body.entity.name for body in contact.bodies} == {"cup", "coaster"}
                for point in contact.points
            )
            if impulse / self.scene.get_timestep() > 12:
                return "premature_contact", False
        tilted = r["supported"] and r["released"] and not r["upright"]
        failure = (
            "unsupported_release" if falling and near else "unstable_placement" if tilted else None
        )
        return failure, all(r.values())

    def _rubric(self):
        cup = self.cup.get_functional_point(0, "pose").p
        coaster = self.coaster.get_functional_point(0, "pose").p
        upright = self.cup.get_pose().to_transformation_matrix()[2, 1] > 0.98
        return {
            "cup_on_coaster": bool(
                np.linalg.norm(cup[:2] - coaster[:2]) < 0.025 and abs(cup[2] - coaster[2]) < 0.015
            ),
            "supported": bool(self.check_actors_contact("cup", "coaster")),
            "upright": bool(upright),
            "released": not self.robot_touching("cup"),
            "stationary": self.stationary("cup"),
        }
