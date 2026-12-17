"""LIBERO / LIBERO side of the policy evaluation interface (docs/specs/interfaces.md §6).

Observations are what LIBERO's own policies read: the agentview and eye-in-hand cameras
(256 x 256, upright), the arm joints, the finger opening and the end-effector pose.

LiberoAdapter.step takes LIBERO's 7-value OSC_POSE action (robosuite 1.4): a normalized
position delta (0:3) and axis-angle rotation delta (3:6), scaled by the controller's output limit
(0.05 m, 0.5 rad) and applied in the world frame (the rotation left-multiplied onto the current
orientation), and a gripper sign (6: -1 opens, +1 closes). Two standard action types:

- `delta_ee`: `delta_pose` is that commanded offset (the normalized action times the output
  limit), so a policy trained on LIBERO's datasets sends exactly what it was trained on.

- `ee`: absolute `ee_pose` target, in the same frame and convention as the observed `ee_pose`
  (world frame: grip-site position + end-effector body quaternion wxyz). Each control step moves
  at most the controller's output limit towards it, so a policy repeats a far target until the
  arm arrives.

The robot is fixed to the table, so the world frame is also the robot's frame for a whole
episode; there is no base or torso to move.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from xsteer.interface.policy_eval import ArmSpec, Embodiment, PolicyIO

FINGER_SPAN = 0.08  # summed finger joint travel of the Panda gripper at full opening
# Control-step limits of LIBERO's standard evaluation per suite (as in the OpenVLA / pi0 LIBERO
# evaluation scripts); an XSteer scene inherits the limit of its parent training task's suite.
SUITE_STEP_LIMIT = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
}
# LIBERO-10 tasks are two subtasks each ("put both ... in the basket"); the others one.
SUITE_SUBTASKS = {"libero_10": 2}


@dataclass
class Frames:
    eef_pos: np.ndarray  # world grip-site position (the ee_pose position)
    eef_rot: np.ndarray  # world end-effector body orientation (the ee_pose orientation)
    output_max: np.ndarray  # (6,) controller output for a normalized input of 1
    gripper_command: float  # internal finger command, -1 open ... 1 closed
    gripper_speed: float


class LiberoPolicyIO(PolicyIO):
    embodiment = Embodiment(
        arms=[ArmSpec(name="main", arm_dof=7, ee_dof=1)],
        cameras={"front": "image", "wrist": "wrist_image"},
        action_types=["delta_ee", "ee"],
        control_hz=20.0,
        ee_frame=(
            "robot0_eef_pos + robot0_eef_quat (wxyz) in the world frame: grip-site position and "
            "end-effector body orientation; the robot base is fixed to the table"
        ),
        extra_state={"gripper_qpos": 2},
    )
    # End-to-end harness: ee_pose is already the grip site (no tcp_offset); the observed gripper
    # value is the measured finger opening. Gripper axes in the ee frame, measured in the
    # simulator: approach = +z (hand body -> grip site), closing = y.
    gripper_axes = ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0))
    e2e_frame = "the world frame (the robot is fixed to the table; z points up)"

    def native_step_limit(self) -> int | None:
        """The parent task's standard-evaluation step limit (task-scaled e2e budgets).

        A Composition entry chains the subtasks of its plan: it gets the parent's limit per
        subtask (a LIBERO-10 parent already counts two) times the number of subtasks.
        """
        from .sim import TRAIN

        entry = getattr(self.adapter, "entry", None)
        for task in (getattr(entry, "base_task", None), getattr(entry, "task", None)):
            row = TRAIN.get(task) if task else None
            if row:
                limit = SUITE_STEP_LIMIT.get(row["suite"])
                if limit and getattr(entry.split, "value", entry.split) == "composition":
                    per_subtask = limit / SUITE_SUBTASKS.get(row["suite"], 1)
                    limit = int(round(per_subtask * max(1, len(entry.reference_plan or []))))
                return limit
        return None

    def standard_observation(self, obs):
        proprio = obs["proprio"]
        fingers = np.abs(np.asarray(proprio["robot0_gripper_qpos"], dtype=np.float64)).sum()
        return {
            "images": {
                standard: obs[native]
                for standard, native in self.embodiment.cameras.items()
                if native in obs
            },
            "state": {
                "joint_pos": np.asarray(proprio["robot0_joint_pos"], dtype=np.float64),
                "gripper": np.array([np.clip(fingers / FINGER_SPAN, 0.0, 1.0)]),
                "ee_pose": np.r_[proprio["robot0_eef_pos"], proprio["robot0_eef_quat"]],
                "gripper_qpos": np.asarray(proprio["robot0_gripper_qpos"], dtype=np.float64),
            },
        }

    def action_from_standard(self, action):
        if "delta_pose" in action:
            # S1 policies: OSC takes deltas scaled to [-1, 1]; the gripper is -1 open, +1 close.
            scale = np.asarray(self.adapter.env.env.robots[0].controller.output_max)
            delta = np.clip(action["delta_pose"] / scale, -1, 1)
            return np.r_[delta, 1 - 2 * action["gripper"]]
        frames = self.frames()
        pose = np.asarray(action["ee_pose"], dtype=np.float64)
        move = pose[:3] - frames.eef_pos
        rotate = mat_to_rotvec(quat_to_mat(pose[3:]) @ frames.eef_rot.T)
        native = np.zeros(7)
        native[:3] = move / frames.output_max[:3]
        native[3:6] = rotate / frames.output_max[3:]
        native[:3] = _limit(native[:3])
        native[3:6] = _limit(native[3:6])
        native[6] = gripper_command(frames, float(action["gripper"][0]))
        return native

    def set_step_limit(self, steps: int) -> None:
        """Move robosuite's episode end beyond the agent's motion budget.

        LIBERO builds its environments with robosuite's default horizon of 1000 steps and
        ignore_done=False, so a budget above 1000 (LIBERO-10 parents, Composition) made every
        step after the 1000th raise "executing action in terminated episode".
        """
        self.adapter.env.env.horizon = int(steps) + 100

    def refresh_observation(self) -> dict:
        """The current native observation without stepping (e2e replay videos)."""
        env = self.adapter.env.env
        return self.adapter.policy_observation(env._get_observations(force_update=True))

    def frames(self) -> Frames:
        env = self.adapter.env.env
        robot = env.robots[0]
        sim = env.sim
        controller = robot.controller
        input_max = np.broadcast_to(np.asarray(controller.input_max, dtype=np.float64), (6,))
        body = sim.model.body_name2id(robot.robot_model.eef_name)
        gripper = robot.gripper
        return Frames(
            eef_pos=np.array(sim.data.site_xpos[robot.eef_site_id], dtype=np.float64),
            eef_rot=quat_to_mat(sim.data.body_xquat[body]),
            output_max=np.asarray(controller.output_max, dtype=np.float64) / input_max,
            gripper_command=float(np.atleast_1d(gripper.current_action)[-1]),
            gripper_speed=float(gripper.speed),
        )


def _limit(normalized: np.ndarray) -> np.ndarray:
    # Shrink, rather than clip per axis, so the step keeps its direction.
    peak = np.abs(normalized).max()
    return normalized / peak if peak > 1 else normalized


def gripper_command(frames: Frames, opening: float) -> float:
    """Sign that brings the Panda finger command to `opening` (1 open -> -1, 0 closed -> 1)."""
    error = (1.0 - 2.0 * np.clip(opening, 0.0, 1.0)) - frames.gripper_command
    return float(np.sign(error)) if abs(error) > frames.gripper_speed / 2 else 0.0


def quat_to_mat(wxyz) -> np.ndarray:
    w, x, y, z = np.asarray(wxyz, dtype=np.float64) / np.linalg.norm(wxyz)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def mat_to_rotvec(matrix) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float64)
    cos = np.clip((np.trace(matrix) - 1) / 2, -1.0, 1.0)
    angle = np.arccos(cos)
    if angle < 1e-9:
        return np.zeros(3)
    if np.pi - angle < 1e-6:
        column = np.argmax(np.diag(matrix))
        axis = (matrix[:, column] + np.eye(3)[column]) / np.sqrt(2 * (1 + matrix[column, column]))
        return axis / np.linalg.norm(axis) * angle
    axis = np.array(
        [matrix[2, 1] - matrix[1, 2], matrix[0, 2] - matrix[2, 0], matrix[1, 0] - matrix[0, 1]]
    )
    return axis / (2 * np.sin(angle)) * angle
