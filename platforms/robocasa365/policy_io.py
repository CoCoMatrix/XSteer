"""RoboCasa365 side of the policy evaluation interface (docs/specs/interfaces.md §6).

Observations carry what RoboCasa's own policy wrappers read (robocasa/wrappers/gym_wrapper.py,
robocasa/utils/lerobot_utils.py): the agentview cameras, the eye-in-hand camera, the arm joints,
the gripper and `robot0_base_to_eef_pos` / `robot0_base_to_eef_quat`.

RoboCasa365Adapter.step takes the 12-value PandaOmron vector (platforms/robocasa365/README.md):
normalized OSC pose deltas in the arm controller's frame (0:6), a gripper sign (6), base velocity
(7:10), torso (10) and the control mode (11). Two standard action types are accepted:

- `delta_ee`: `delta_pose` is the arm controller's commanded offset (dxyz in m + axis-angle in
  rad, in the controller frame), i.e. the native normalized action times the controller output
  limit (0.05 m, 0.5 rad), so a policy trained on RoboCasa's datasets sends exactly what it was
  trained on. Optional `base_motion` (forward, side, yaw velocity, torso; each in [-1, 1]) and
  `base_mode` (1 drives the base) reach the mobile base.
- `ee`: absolute `ee_pose` target in the same frame and convention as the observed `ee_pose`
  (used by the end-to-end harness). Each control step the arm moves at most the output limit
  towards it, so a policy repeats a far target until the arm arrives. Base and torso stay at the
  adapter's no-op values; the harness moves them through `with_mobility`.

`ee` targets are converted to the controller's frame here: the controller is referenced to the arm
mount (`robot0_right_center`), the observation to `mobilebase0_center`. Both sites sit on the
torso lift (`mobilebase0_support`), so the ee_pose frame moves with the base and with the torso
height (torso range 0-0.34 m, starting at 0).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from xsteer.interface.policy_eval import ArmSpec, Embodiment, PolicyIO

ARM = "right"  # robosuite's name for the PandaOmron arm
FINGER_SPAN = 0.08  # summed finger joint travel of the Panda gripper at full opening
GRIPPER = slice(6, 7)


@dataclass
class Frames:
    """World-frame poses the conversion needs, read from the simulator each step."""

    base_pos: np.ndarray  # mobile-base frame: the frame of the observed ee_pose
    base_rot: np.ndarray
    controller_pos: np.ndarray  # arm-mount frame: the OSC controller's reference
    controller_rot: np.ndarray
    eef_pos: np.ndarray  # grip site position (the ee_pose position)
    eef_rot: np.ndarray  # end-effector body orientation (the ee_pose orientation)
    output_max: np.ndarray  # (6,) controller output for a normalized input of 1
    gripper_command: float  # current internal finger command, -1 open ... 1 closed
    gripper_speed: float  # change of that command per step


CAMERAS = {
    "center": "robot0_agentview_center",
    "wrist": "robot0_eye_in_hand",
    "left": "robot0_agentview_left",
    "right": "robot0_agentview_right",
}


class RoboCasa365PolicyIO(PolicyIO):
    success_every_step = True
    embodiment = Embodiment(
        arms=[ArmSpec(name="main", arm_dof=7, ee_dof=1)],
        cameras=CAMERAS,
        # delta_ee: S1 policies trained on RoboCasa's datasets (normalized OSC deltas).
        # ee: absolute targets, used by the end-to-end harness.
        action_types=["delta_ee", "ee"],
        control_hz=20.0,
        ee_frame=(
            "robot0_base_to_eef_pos + robot0_base_to_eef_quat (wxyz): grip-site position and "
            "end-effector body orientation in the mobilebase0_center frame (on the torso lift, "
            "so it moves with the base and the torso height), as RoboCasa's lerobot datasets "
            "store them"
        ),
        extra_state={"base_pose": 7, "gripper_qpos": 2},
        # base_motion: forward, side, yaw velocity and torso height, each in [-1, 1].
        # base_mode: 1 drives the base, 0 the arm. Both default to 0 (delta_ee actions only).
        extra_action={"base_motion": 4, "base_mode": 1},
    )

    # End-to-end harness: the ee_pose position is already the grip site (no tcp_offset), and the
    # observed gripper value is the measured finger opening. Gripper axes in the ee frame
    # (measured in the simulator): approach = +z (hand body -> grip site), closing = y (the
    # Panda fingers slide along +-y of the end-effector body).
    gripper_axes = ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0))

    def native_step_limit(self) -> int | None:
        """RoboCasa's own evaluation horizon for the entry's parent task (task-scaled budgets).

        The horizon comes from robocasa.utils.dataset_registry (the step limit RoboCasa uses to
        evaluate policies on that task). A Composition entry chains several subtasks with the
        first as its base task, so it gets that horizon once per subtask of its plan. The env is
        made with ignore_done=True, so the episode never ends on its own.
        """
        from robocasa.utils.dataset_registry import ATOMIC_TASK_DATASETS, COMPOSITE_TASK_DATASETS

        entry = getattr(self.adapter, "entry", None)
        if entry is None:
            return None
        for task in (entry.base_task, entry.task):
            row = ATOMIC_TASK_DATASETS.get(task) or COMPOSITE_TASK_DATASETS.get(task)
            if row and row.get("horizon"):
                horizon = int(row["horizon"])
                if getattr(entry.split, "value", entry.split) == "composition":
                    horizon *= max(1, len(entry.reference_plan or []))
                return horizon
        return None

    def standard_observation(self, obs):
        fingers = np.abs(np.asarray(obs["robot0_gripper_qpos"], dtype=np.float64)).sum()
        return {
            "images": {
                standard: obs[f"{native}_image"]
                for standard, native in self.embodiment.cameras.items()
                if f"{native}_image" in obs
            },
            "state": {
                "joint_pos": np.asarray(obs["robot0_joint_pos"], dtype=np.float64),
                "gripper": np.array([np.clip(fingers / FINGER_SPAN, 0.0, 1.0)]),
                "ee_pose": np.r_[obs["robot0_base_to_eef_pos"], obs["robot0_base_to_eef_quat"]],
                "gripper_qpos": np.asarray(obs["robot0_gripper_qpos"], dtype=np.float64),
                **(
                    {"base_pose": np.r_[obs["robot0_base_pos"], obs["robot0_base_quat"]]}
                    if "robot0_base_pos" in obs
                    else {}
                ),
            },
        }

    def action_from_standard(self, action):
        if "delta_pose" in action:
            # S1 policies: OSC deltas in the controller frame, scaled to [-1, 1]; the gripper
            # command is -1 open, +1 close; optional base / torso motion and mode switch.
            delta = np.clip(action["delta_pose"] / self.delta_scale(), -1, 1)
            base = np.clip(action.get("base_motion", np.zeros(4)), -1, 1)
            mode = 1.0 if action.get("base_mode", np.zeros(1))[0] >= 0.5 else -1.0
            return np.r_[delta, 1 - 2 * action["gripper"], base, mode]
        frames = self.frames()
        native = np.asarray(self.adapter.noop_action(), dtype=np.float64).copy()
        native[:6] = arm_command_to_pose(frames, action["ee_pose"])
        native[GRIPPER] = gripper_command(frames, float(action["gripper"][0]))
        return native

    def delta_scale(self) -> np.ndarray:
        """The arm controller's output limit: delta_pose for a normalized action of 1."""
        arm = self.adapter.env.robots[0].composite_controller.part_controllers[ARM]
        return np.asarray(arm.output_max, dtype=np.float64)

    def set_cameras(self, enabled: bool) -> None:
        """Render the cameras on the following steps or not (optional end-to-end hook).

        An end-to-end move only shows the frame after it, and OSMesa rendering of the four
        cameras is about 85% of a control step (measured 0.31 s vs 0.04 s per step).
        """
        observables = self.adapter.env._observables
        for camera in self.embodiment.cameras.values():
            observables[f"{camera}_image"].set_enabled(enabled)

    def refresh_observation(self) -> dict:
        """The current native observation without stepping (after `set_cameras(True)`)."""
        env = self.adapter.env
        return self.adapter._policy_obs(env._get_observations(force_update=True))

    # ------------------------------------------------ optional end-to-end mobility hooks
    # Not part of the standard action (which keeps base and torso still): RobotSession offers
    # `move_base` / `torso` commands only on platforms that implement these three methods.

    def mobility_limits(self) -> dict:
        """Torso travel (m) of this robot."""
        sim = self.adapter.env.sim
        low, high = sim.model.jnt_range[sim.model.joint_name2id(self._torso_joint())]
        return {"torso_range_m": (float(low), float(high))}

    def mobility_state(self) -> dict:
        """World pose of the mobile-base frame (the ee_pose frame) and the torso height.

        RoboCasa's lerobot datasets store the same as `base_position` / `base_rotation`; the
        world frame only serves as odometry (RobotSession reports it relative to the start).
        """
        env = self.adapter.env
        sim = env.sim
        frames = self.frames()
        return {
            "base_xy": frames.base_pos[:2].copy(),
            "base_yaw": float(np.arctan2(frames.base_rot[1, 0], frames.base_rot[0, 0])),
            "torso_m": float(sim.data.qpos[sim.model.get_joint_qpos_addr(self._torso_joint())]),
        }

    def with_mobility(self, native, base=None, torso=None) -> np.ndarray:
        """Add normalized base velocity (forward, left, turn; current base frame) and a torso
        height change (m) to a native action from `action_from_standard`."""
        native = np.asarray(native, dtype=np.float64).copy()
        robot = self.adapter.env.robots[0]
        split = robot.composite_controller._action_split_indexes
        if base is not None:
            start, end = split["base"]
            native[start:end] = np.clip(np.asarray(base, dtype=np.float64), -1.0, 1.0)
        if torso is not None:
            start, end = split["torso"]
            controller = robot.composite_controller.part_controllers["torso"]
            scale = float(np.atleast_1d(controller.output_max)[0])
            native[start:end] = np.clip(torso / scale, -1.0, 1.0)
        return native

    def _torso_joint(self) -> str:
        names = self.adapter.env.sim.model.joint_names
        return next(n for n in names if n.endswith("joint_torso_height"))

    def frames(self) -> Frames:
        env = self.adapter.env
        sim = env.sim
        robot = env.robots[0]
        controller = robot.composite_controller.part_controllers[ARM]

        def site(name):
            index = sim.model.site_name2id(name)
            return (
                np.array(sim.data.site_xpos[index], dtype=np.float64),
                np.array(sim.data.site_xmat[index], dtype=np.float64).reshape(3, 3),
            )

        base_pos, base_rot = site(robot.robot_model.base.correct_naming("center"))
        controller_pos, controller_rot = site(
            f"{controller.naming_prefix}{controller.part_name}_center"
        )
        body = sim.model.body_name2id(robot.robot_model.eef_name[ARM])
        input_max = np.broadcast_to(np.asarray(controller.input_max, dtype=np.float64), (6,))
        gripper = robot.gripper[ARM]
        return Frames(
            base_pos=base_pos,
            base_rot=base_rot,
            controller_pos=controller_pos,
            controller_rot=controller_rot,
            eef_pos=np.array(sim.data.site_xpos[robot.eef_site_id[ARM]], dtype=np.float64),
            eef_rot=quat_to_mat(sim.data.body_xquat[body]),
            output_max=np.asarray(controller.output_max, dtype=np.float64) / input_max,
            gripper_command=float(np.atleast_1d(gripper.current_action)[-1]),
            gripper_speed=float(gripper.speed),
        )


# ------------------------------------------------------------------ conversions


def arm_command_to_pose(frames: Frames, pose) -> np.ndarray:
    """Normalized OSC delta (6,) that moves the end effector towards an absolute ee_pose."""
    pose = np.asarray(pose, dtype=np.float64)
    target_pos = frames.base_pos + frames.base_rot @ pose[:3]
    target_rot = frames.base_rot @ quat_to_mat(pose[3:])
    return _osc(frames, target_pos - frames.eef_pos, target_rot @ frames.eef_rot.T)


def _osc(frames: Frames, move_world: np.ndarray, rotate_world: np.ndarray) -> np.ndarray:
    # OSC "delta" input in the controller frame: goal = achieved + delta, with the rotation
    # left-multiplied onto the current orientation.
    to_controller = frames.controller_rot.T
    move = to_controller @ move_world
    rotate = mat_to_rotvec(to_controller @ rotate_world @ frames.controller_rot)
    return np.r_[
        _limit(move / frames.output_max[:3]),
        _limit(rotate / frames.output_max[3:]),
    ]


def _limit(normalized: np.ndarray) -> np.ndarray:
    # Shrink, rather than clip per axis, so the step keeps its direction.
    peak = np.abs(normalized).max()
    return normalized / peak if peak > 1 else normalized


def gripper_command(frames: Frames, opening: float) -> float:
    """Sign the Panda gripper action needs to bring its finger command to `opening`.

    PandaGripper.format_action moves an internal command by `speed` per step in the direction of
    the action's sign (-1 open, 1 closed); opening 1 maps to -1 and opening 0 to 1.
    """
    error = (1.0 - 2.0 * np.clip(opening, 0.0, 1.0)) - frames.gripper_command
    return float(np.sign(error)) if abs(error) > frames.gripper_speed / 2 else 0.0


# ------------------------------------------------------------------ rotations


def quat_to_mat(wxyz) -> np.ndarray:
    w, x, y, z = np.asarray(wxyz, dtype=np.float64) / np.linalg.norm(wxyz)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def rotvec_to_mat(rotvec) -> np.ndarray:
    rotvec = np.asarray(rotvec, dtype=np.float64)
    angle = np.linalg.norm(rotvec)
    if angle < 1e-12:
        return np.eye(3)
    axis = rotvec / angle
    half = angle / 2
    return quat_to_mat(np.r_[np.cos(half), np.sin(half) * axis])


def mat_to_rotvec(matrix) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float64)
    cos = np.clip((np.trace(matrix) - 1) / 2, -1.0, 1.0)
    angle = np.arccos(cos)
    if angle < 1e-9:
        return np.zeros(3)
    if np.pi - angle < 1e-6:
        # Near a half turn the antisymmetric part vanishes; read the axis from R + I.
        column = np.argmax(np.diag(matrix))
        axis = (matrix[:, column] + np.eye(3)[column]) / np.sqrt(2 * (1 + matrix[column, column]))
        return axis / np.linalg.norm(axis) * angle
    axis = np.array(
        [matrix[2, 1] - matrix[1, 2], matrix[0, 2] - matrix[2, 0], matrix[1, 0] - matrix[0, 1]]
    )
    return axis / (2 * np.sin(angle)) * angle
