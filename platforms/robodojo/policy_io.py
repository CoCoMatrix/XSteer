"""RoboDojo side of the policy evaluation interface (docs/specs/interfaces.md §6).

Observations come from the native `obs["state"]` and `obs["vision"]`, exactly what RoboDojo's
own policy clients read. Actions go through RoboDojoAdapter.step in the adapter's control
mode: "joint" (14 values) or "ee" (16 values, native `<arm>_ee_pose` targets for the
native IK).
"""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np

from platforms.robodojo.adapter import TCP_OFFSET_LINK6_X_M
from xsteer.interface.policy_eval import ArmSpec, Embodiment, PolicyIO

ARMS = ("left", "right")


class RoboDojoPolicyIO(PolicyIO):
    embodiment = Embodiment(
        arms=[ArmSpec(name=arm, arm_dof=6, ee_dof=1) for arm in ARMS],
        cameras={
            "head": "cam_head",
            "left_wrist": "cam_left_wrist",
            "right_wrist": "cam_right_wrist",
        },
        action_types=["joint", "ee"],
        control_hz=25.0,
        ee_frame=(
            "native <arm>_ee_pose: end link (link6 flange) pose, xyz + wxyz, in the "
            "environment frame (world minus the env origin); the TCP is 0.145 m along the "
            "flange x axis. The native IK takes the same pose."
        ),
    )

    # End-to-end frontier models (xsteer/agents/e2e_harness.py) see and command the grasp point,
    # in the environment frame shared by both arms.
    tcp_offset = (TCP_OFFSET_LINK6_X_M, 0.0, 0.0)
    # Gripper axes in the ee frame: approach = x (towards the fingertips), closing = y (the URDF's
    # finger joints 7/8 slide along +-y of the end link).
    gripper_axes = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    e2e_frame = "one fixed frame shared by both arms (z points up)"

    def use_action_type(self, action_type: str) -> None:
        super().use_action_type(action_type)
        self.adapter.control_mode = action_type

    def finish_rule(self) -> str | None:
        """e2e harness: what success requires of the robot itself at the end, as a sentence.

        The native success checks of most tasks include all_robot_back_to_origin (each end
        effector within 0.15 m per axis and 20 deg of its reset pose), and some
        is_all_gripper_open, while the suite instructions do not say so.
        """
        need = self.adapter.finish_requirements()
        steps = []
        if "grippers_open" in need:
            steps.append("let go of everything and open both grippers fully")
        if "arms_home" in need:
            steps.append(
                "move both arms back to the gripper poses they had at the start (the `start` "
                "reply shows them; the check allows up to 0.15 m along each axis and 20 degrees)"
            )
        if not steps:
            return None
        return "Before you finish, " + ", then ".join(steps) + "; the result is judged there."

    def success_without_finish(self) -> bool:
        """e2e harness: success now with the arms-home / grippers-open checks counted as passed."""
        return self.adapter.success_without_finish()

    def set_ik_guard(self, max_joint_step_rad: float | None) -> None:
        """e2e harness: solve ee targets here and keep joints continuous (None: native IK)."""
        self.adapter.ik_guard_rad = max_joint_step_rad

    def ik_blocked(self) -> dict[str, str]:
        """Arms the IK guard held on the last step instead of jumping: arm -> wrist_limit/flip."""
        return self.adapter.ik_blocked()

    def native_step_limit(self) -> int | None:
        """The task's own control-step budget (RoboDojo's step_lim), set at reset."""
        env = getattr(self.adapter, "env", None)
        limit = getattr(env, "step_lim", None)
        return int(limit) if limit else None

    def set_step_limit(self, steps: int) -> None:
        """Move the native end of the episode (used for task-scaled agent budgets)."""
        self.adapter.env.step_lim = int(steps)

    @contextmanager
    def continue_after_success(self):
        """Run one step; reopen the episode if RoboDojo ended it on success (harness only).

        RoboDojo's is_episode_end sets end_flag (and keeps success) once the task reward is
        reached, after which the adapter refuses to step. The harness judges success itself,
        so it reopens the episode while the native step limit is not reached.
        """
        yield
        env = self.adapter.env
        if env.end_flag[0] and env.success[0] and env.take_action_cnt[0] < env.step_lim:
            env.end_flag[0] = False

    def measured_gripper(self) -> dict[str, float]:
        """Each arm's measured finger opening in [0, 1] (e2e harness).

        The observation reports the last gripper command once one is issued.
        """
        measured = self.adapter.noop_action()
        width = 7 if self.adapter.control_mode == "joint" else 8
        return {arm: float(measured[i * width + width - 1]) for i, arm in enumerate(ARMS)}

    def episode_over(self) -> bool:
        env = getattr(self.adapter, "env", None)
        return bool(env is not None and env.end_flag[0])

    def standard_observation(self, obs):
        native = obs["state"]
        state = {}
        measured = None
        for arm in ARMS:
            state[f"{arm}_joint_pos"] = native[f"{arm}_arm_joint_state"]
            state[f"{arm}_ee_pose"] = native[f"{arm}_ee_pose"]
            gripper = native.get(f"{arm}_ee_joint_state")
            if gripper is None:  # no command issued yet: read the measured opening
                if measured is None:
                    measured = self.adapter.noop_action()
                width = 7 if self.adapter.control_mode == "joint" else 8
                index = ARMS.index(arm) * width + width - 1
                gripper = measured[index : index + 1]
            state[f"{arm}_gripper"] = np.clip(np.asarray(gripper, dtype=np.float64), 0, 1)
        return {
            "images": {
                standard: obs["vision"][native_name]["color"]
                for standard, native_name in self.embodiment.cameras.items()
            },
            "state": state,
        }

    def action_from_standard(self, action):
        # The vector RoboDojoAdapter.step takes in the current control mode.
        pose = "ee_pose" if "left_ee_pose" in action else "joint_pos"
        return np.concatenate([action[f"{arm}_{key}"] for arm in ARMS for key in (pose, "gripper")])
