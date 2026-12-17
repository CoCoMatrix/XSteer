"""Mother task: official stack_bowls.
Change: add one fixed static obstacle; preserve all native object poses.
Success: the unchanged official completion condition. Physical expert is privileged.
"""

import numpy as np

from platforms.robodojo.tasks._motion_control import MotionExpert, downward_grasp
from platforms.robodojo.tasks._motion_scene import MotionSceneMixin, positive_metres


class BowlsExpert(MotionExpert):
    def solve(self):
        from scipy.spatial.transform import Rotation

        base = self.object("bowl0")
        for i, label in enumerate(("bowl1", "bowl2"), 1):
            pose = self.object(label)
            # Default outer rim is occluded by the added wall for bowl1.
            side = 1 if label == "bowl1" and hasattr(self.env, "motion_boxes") else -1
            grasp = downward_grasp(
                pose[:3, 3]
                + [side * self.options.get("radius", 0.055), 0, self.options.get("grasp_z", 0.023)]
            )
            angle = np.deg2rad(self.options.get("tilt", 45.0))
            radial, down = np.array([side, 0.0, 0.0]), np.array([0.0, 0.0, -1.0])
            approach = -np.sin(angle) * radial + np.cos(angle) * down
            closing = np.cos(angle) * radial + np.sin(angle) * down
            grasp[:3, :3] = np.column_stack((approach, closing, np.cross(approach, closing)))
            if self.options.get("style", "rim") == "body":
                # The lower outside diameter fits the native jaw aperture. A
                # horizontal approach avoids descending through the wider rim.
                direction = np.array([0.0, 1.0, 0.0])
                if label == "bowl1" and not hasattr(self.env, "motion_boxes"):
                    direction = np.array([1.0, 0.0, 0.0])
                closing = np.array([direction[1], -direction[0], 0.0])
                grasp[:3, :3] = np.column_stack((direction, closing, np.cross(direction, closing)))
                grasp[:3, 3] = pose[:3, 3] + [0, 0, self.options.get("body_z", -0.010)]
            self.pickup(label, grasp, self.options.get("opening", 0.0), lift=0.16)
            goal = base.copy()
            # Circular bowls have no goal yaw; bring the held rim to the front.
            yaw = -90 * side
            if label == "bowl1" and not hasattr(self.env, "motion_boxes"):
                yaw = self.options.get("native_first_yaw", 0.0)
            goal[:3, :3] = Rotation.from_euler("z", yaw, degrees=True).as_matrix() @ base[:3, :3]
            # Release above the target rim; let gravity perform the nesting.
            goal[2, 3] += 0.020 * i + 0.035
            self.place(goal, radius=0.07)
            self.home_arms()
        return self.finish()


def solve(adapter, entry):
    """Run real robot actions; never set object poses or reward flags."""

    result = BowlsExpert(adapter, entry).solve()
    if not adapter.check_success(entry)["success"]:
        raise RuntimeError(f"Physical stack_bowls_motion solver failed: {result}")
    return result


def __getattr__(name):
    """Load the native subclass on demand, after Isaac AppLauncher starts.

    RoboDojo's task registry obtains it with getattr(module, task_name).
    Geometry, diagnostics and the physical expert remain importable on CPU.
    """
    if name != "stack_bowls_motion":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from task.RoboDojo.tasks.stack_bowls import stack_bowls

    class stack_bowls_motion(MotionSceneMixin, stack_bowls):
        """Mother: stack_bowls. Change: add a fixed obstacle; preserve native poses.
        Success: inherited native reward, with original budget and robot settings.
        """

        mother_task = "stack_bowls"
        xsteer_task_name = "stack_bowls_motion"
        motion_prompt = "Stack the three bowls together, while avoiding the obstacle."
        raised_labels = ()
        obstacle_xy = (-0.355, -0.064)
        obstacle_anchors = ("bowl1",)
        obstacle_slide_m = 0.05

        def __init__(
            self,
            config,
            app,
            *,
            obstacle_length=0.016,
            obstacle_width=0.15,
            obstacle_height=0.13,
            **kwargs,
        ):
            self.obstacle_length = positive_metres(obstacle_length, "obstacle_length")
            self.obstacle_width = positive_metres(obstacle_width, "obstacle_width")
            self.obstacle_height = positive_metres(obstacle_height, "obstacle_height")
            if "obstacle_enabled" in kwargs:
                raise ValueError(
                    "Motion tasks always include their scene modification; "
                    "obstacle_enabled is unsupported"
                )
            super().__init__(config, app, **kwargs)

    globals()[name] = stack_bowls_motion
    return stack_bowls_motion
