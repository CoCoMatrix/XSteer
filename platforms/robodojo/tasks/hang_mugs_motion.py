"""Mother task: official hang_mugs.
Change: raise only the initial target z coordinates on static pedestals.
Success: the unchanged official completion condition. Physical expert is privileged.
"""

import numpy as np

from platforms.robodojo.tasks._motion_control import MotionExpert, downward_grasp
from platforms.robodojo.tasks._motion_robot import ExpertFailure, pose_matrix
from platforms.robodojo.tasks._motion_scene import MotionSceneMixin, positive_metres


class HangMugsExpert(MotionExpert):
    def solve(self):
        self.options.setdefault("mug1_rim_angles", (-150,))
        from scipy.spatial.transform import Rotation, Slerp

        self.options.setdefault("orientation_height", 1.0)
        self.options.setdefault("orientation_y", -0.17)
        self.options.setdefault("joint_reorient", True)
        self.options.setdefault("min_reorient_duration", 1.6)
        self.options.setdefault("joint_carry", True)
        self.options.setdefault("reorient_frames", 40)
        # Four returns home (one per mug plus the final one) used 767 of the 800 native
        # actions; a faster joint-space return keeps the run inside the budget.
        self.options.setdefault("home_max_delta", 0.18)
        rack = self.object("cup_holder")
        supports = self.metadata("cup_holder")["passive"]["functional"]["handle_support_point"][
            "frame"
        ]
        # Clear the middle mug first; the left wrist's rack approach otherwise
        # sweeps through its initial pedestal position.
        for label, support_index in zip(("mug1", "mug0", "mug2"), (5, 1, 0), strict=True):
            obj = self.object(label)
            lo, hi = self.bounds(label)
            # Approach the front rim from above, clear of the pedestal and handle.
            center = self.metadata(label)["active"]["place"]["up"]["contact_circle"]["center"]
            body_center = (obj @ [center[0], 0.0, 0.0, 1.0])[:3]
            radius = (hi[1] - lo[1]) / 2 - 0.002
            z = self.options.get("rim_grasp_z", hi[2] - 0.018)
            handle = pose_matrix(self.metadata(label)["active"]["functional"]["handle"]["frame"][0])
            support = rack @ pose_matrix(supports[support_index])
            planned_roll = None
            self.options["grasp_flips"] = (1.0, -1.0)
            if label == "mug1":
                self.select_arm("left")
                feasible = []
                for angle_degrees in self.options.get("mug1_rim_angles", (180, 150, -150)):
                    angle = np.deg2rad(angle_degrees)
                    radial = np.array([np.cos(angle), np.sin(angle), 0.0])
                    local = np.array([center[0], 0, z]) + radius * radial
                    raw = downward_grasp((obj @ np.r_[local, 1.0])[:3], obj[:3, :3] @ radial)
                    for flip in (1.0, -1.0):
                        candidate = raw.copy()
                        candidate[:3, 1:3] *= flip
                        relative = np.linalg.inv(candidate) @ obj
                        pre = candidate.copy()
                        pre[2, 3] += 0.05
                        for degrees in (0, 180):
                            spin = np.eye(4)
                            spin[:3, :3] = Rotation.from_euler(
                                "z", degrees, degrees=True
                            ).as_matrix()
                            goal = support @ spin @ np.linalg.inv(handle)
                            stage = goal.copy()
                            stage[:3, 3] = [-0.02, -0.26, 1.0]
                            approach = goal.copy()
                            approach[:3, 3] += support[:3, 0] * 0.065 + [0, 0, 0.035]
                            try:
                                q_pick = self.ik(pre)
                                self.ik(candidate)
                                q_goal = self.ik(goal @ np.linalg.inv(relative))
                                self.ik(approach @ np.linalg.inv(relative))
                                q_stage = self.ik(stage @ np.linalg.inv(relative))
                            except ExpertFailure:
                                continue
                            cost = np.linalg.norm(q_pick - self.action[:6]) + np.linalg.norm(
                                q_goal[3:5]
                            )
                            feasible.append(
                                (cost, candidate, degrees, angle_degrees, q_pick, q_stage)
                            )
                if not feasible:
                    raise ExpertFailure("No rim grip reaches a stable middle-mug hanging pose")
                planner = self.rm.planner[self.robot.robot_name]
                planned = None
                for candidate in sorted(feasible, key=lambda item: item[0]):
                    if planner.plan_joint(candidate[4], candidate[5]).get("status") == "Success":
                        planned = candidate
                        break
                if planned is None:
                    raise ExpertFailure("No native planned path for the reachable mug rim grips")
                _, grasp, planned_roll, angle_degrees, _, _ = planned
                self.options["grasp_flips"] = (1.0,)
                self.metrics.setdefault("task_conditioned_grasps", []).append(
                    {"label": label, "rim_angle_degrees": angle_degrees, "roll": planned_roll}
                )
            else:
                grasp = downward_grasp(body_center + [0, -radius, z], (0, 1, 0))
            self.pickup(label, grasp, 0.0, lift=0.12)
            self.options["joint_reorient"] = label != "mug0"
            self.options["joint_carry"] = False
            self.options["orientation_x"] = -0.16 if self.arm == "left" else 0.15
            self.options["orientation_y"] = -0.17
            self.options["direct_joint_stage"] = False
            if label == "mug1":
                self.options.update(orientation_x=-0.02, orientation_y=-0.26)
            candidates = []
            actual = self.object(label)
            rolls = (
                (planned_roll,)
                if planned_roll is not None
                else ((-30,) if label == "mug0" else (0, 180, -30, 30, 150, 210))
            )
            for degrees in self.options.get("hanging_rolls", rolls):
                spin = np.eye(4)
                spin[:3, :3] = Rotation.from_euler("z", degrees, degrees=True).as_matrix()
                goal = support @ spin @ np.linalg.inv(handle)
                staged = actual.copy()
                staged[:3, 3] = [self.options["orientation_x"], self.options["orientation_y"], 1.0]
                rotations = Slerp([0, 1], Rotation.from_matrix([actual[:3, :3], goal[:3, :3]]))
                try:
                    for fraction in (
                        (1.0,) if self.options["joint_reorient"] else (0.25, 0.5, 0.75, 1.0)
                    ):
                        staged[:3, :3] = rotations(fraction).as_matrix()
                        self.ik(staged @ np.linalg.inv(self.held_transform))
                    q = self.ik(goal @ np.linalg.inv(self.held_transform))
                except ExpertFailure:
                    continue
                cost = np.linalg.norm(q - self.action[self.offset : self.offset + 6])
                if degrees not in (0, 180):
                    cost += 10.0
                candidates.append((cost, degrees, goal))
            if not candidates:
                raise ExpertFailure(f"No reachable hanging orientation for {label}")
            _, degrees, goal = min(candidates, key=lambda item: item[0])
            self.metrics.setdefault("hanging_goals", []).append(
                {
                    "label": label,
                    "support": support_index,
                    "roll_degrees": degrees,
                    "reachable_rolls": [item[1] for item in candidates],
                }
            )
            # Slide the handle over the free branch end, then lower onto the branch.
            approach = goal.copy()
            approach[:3, 3] += support[:3, 0] * 0.065 + np.array([0, 0, 0.035])
            self.carry(approach)
            above = goal.copy()
            above[2, 3] += 0.025
            self.phase = label + "_thread_handle"
            self.align_held(above)
            self.phase = label + "_seat_handle"
            self.align_held(goal, frames=6)
            self.phase = label + "_release"
            self.jaws(1.0)
            self.hold(4)
            self.held_label = None
            self.phase = label + "_withdraw_from_rim"
            retreat = self.tcp()
            retreat[:3, 3] -= retreat[:3, 0] * 0.06
            self.move_tcp(retreat, frames=8)
            retreat[2, 3] += 0.06
            self.move_tcp(retreat, frames=6)
            self.home_arms()
        return self.finish()


def solve(adapter, entry):
    """Run real robot actions; never set object poses or reward flags."""

    result = HangMugsExpert(adapter, entry).solve()
    if not adapter.check_success(entry)["success"]:
        raise RuntimeError(f"Physical hang_mugs_motion solver failed: {result}")
    return result


def __getattr__(name):
    """Load the native subclass on demand, after Isaac AppLauncher starts.

    RoboDojo's task registry obtains it with getattr(module, task_name).
    Geometry, diagnostics and the physical expert remain importable on CPU.
    """
    if name != "hang_mugs_motion":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from task.RoboDojo.tasks.hang_mugs import hang_mugs

    class hang_mugs_motion(MotionSceneMixin, hang_mugs):
        """Mother: hang_mugs. Change: raise the target z coordinates on pedestals.
        Success: inherited native reward, with original budget and robot settings.
        """

        mother_task = "hang_mugs"
        xsteer_task_name = "hang_mugs_motion"
        motion_prompt = (
            "Adjust your grasping height to pick up each mug from its raised pedestal, "
            "then hang all the mugs on the mug rack."
        )
        raised_labels = (
            "mug0",
            "mug1",
            "mug2",
        )
        obstacle_xy = None

        def __init__(self, config, app, *, pedestal_height=0.035, **kwargs):
            self.pedestal_height = positive_metres(pedestal_height, "pedestal_height")
            if "obstacle_enabled" in kwargs:
                raise ValueError(
                    "Motion tasks always include their scene modification; "
                    "obstacle_enabled is unsupported"
                )
            super().__init__(config, app, **kwargs)

    globals()[name] = hang_mugs_motion
    return hang_mugs_motion
