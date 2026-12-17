"""RoboCasa GR1 side of the policy evaluation interface (docs/specs/interfaces.md §6).

Action types:

- joint: absolute joint targets of both arms, the six Fourier hand commands per hand (finger
  joint targets in rad, clipped to [-3, 3] like the teleoperated demos) as `<arm>_gripper`, and
  optionally the waist (left out, the waist holds its target).
- ee: what end-to-end frontier models use (xsteer/agents/e2e_harness.py), after
  use_action_type("ee"). `<arm>_ee_pose` is then the grasp point of that hand (the palm-frame
  grasp centre the annotations use, raw/replay.py GRASP_CENTER_PALM_M) with the orientation of
  the hand's eef body, xyz + wxyz in the robot-base frame, and `<arm>_gripper` is one hand
  opening in [0, 1] (1 = open). When a target changes, a kinematic IK (damped least squares
  within joint limits, no collision checking) solves for both hands' targets from the current
  joints: first with the arms alone; only if a hand cannot reach its target that way, with the
  waist (yaw, pitch, roll) and both arms together, so the other hand keeps its pose while the
  waist turns. Most Semantic / Spatial / Novel objects lie beyond the arms' reach with the
  waist still (xsteer-agent/runs/gr1_reach_survey.jsonl). The joints then move to the solution
  along a straight line in joint space, at most JOINT_STEP_RAD (arms) / WAIST_STEP_RAD (waist)
  per control step, through the native absolute joint-position controllers. The base frame
  of ee_pose is the pelvis, below the waist, so targets stay fixed in the room.
  The opening drives the five flexion commands together (a power grasp): command = 1 - opening,
  since a command c >= 0 bends a finger to about c rad and c <= 0 keeps it straight; the thumb
  rotation stays opposite the fingers at every opening (THUMB_OPPOSED), which grasps small
  objects better than sweeping the thumb in while closing (gr1_scripted_grasp.py).
"""

from __future__ import annotations

import numpy as np

from xsteer.interface.policy_eval import ArmSpec, Embodiment, PolicyIO

from .sim import CAMERA, GRASP_CENTER_PALM_M, HANDS

# robot0_joint_pos: waist (yaw, pitch, roll), right arm, left arm.
JOINTS = {"waist": slice(0, 3), "right": slice(3, 10), "left": slice(10, 17)}

# Upstream's GR00T evaluation (robocasa-gr1-tabletop-tasks README, simulation_service.py
# --max_episode_steps 720) gives every one of the 24 tabletop tasks 720 control steps. The env
# itself is made with ignore_done=True and never ends the episode.
NATIVE_HORIZON = 720
# A parent task ("PnP<object>To<container>Close") is two subtasks, placing and closing, in that
# horizon; Composition entries chain more, so they get this many steps per subtask of their plan.
STEPS_PER_SUBTASK = NATIVE_HORIZON // 2

# ee control (measured in sim, xsteer-agent/probes/gr1_hand_probe.py and gr1_ee_probe.py).
JOINT_STEP_RAD = 0.05  # most any arm joint target moves per control step (1 rad/s at 20 Hz)
WAIST_STEP_RAD = 0.015  # the waist swings both arms, so it turns slowly (0.3 rad/s)
WAIST_SETTLED_RAD = 2e-4  # measured waist this near its solution: the arms' solution stands
IK_ITERATIONS = 100
IK_MAX_ITERATION_RAD = 0.3  # largest joint change in one IK iteration
IK_RESTARTS = 6  # extra seeds near the current joints when the first solve stalls
IK_RESTART_NOISE_RAD = 0.6
IK_DAMPING = 0.05
IK_TOLERANCE = (1e-3, np.radians(0.5))
ROTATION_WEIGHT = 0.3  # metres per radian in the IK error
# For an unreachable target (often: an orientation the limited wrist cannot take at that point),
# a last descent with this weight keeps the grasp point near the target and gives up on the
# orientation first, instead of swinging the hand away to approach the orientation.
UNREACHABLE_ROTATION_WEIGHT = 0.05
# When a target cannot be reached exactly, an open hand gives up orientation first (above), but a
# closed hand, which may be holding something, keeps its orientation with this weight and stops
# short instead: a tilting fist of a five-fingered hand lets the object slide out (the 2026-11-28
# round dropped carried objects exactly there; xsteer-agent/probes/gr1_carry_probe.py).
HELD_ROTATION_WEIGHT = 1.0
CLOSED_BELOW = 0.5  # a hand commanded below this opening counts as closed
# Good enough to leave the waist alone: well inside the harness's arrival check (0.5 cm, 3
# degrees). Deciding on IK_TOLERANCE instead turned the waist for a held hand's 1 mm residual.
ACCEPT_TOLERANCE = (3e-3, np.radians(2.0))
# In the waist solve, a hand already at its target (one being held still, perhaps holding
# something) weighs this much more than a hand being moved, so turning the waist for one hand
# does not pull the other one away (gr1_waist_hold_probe.py).
HELD_PRIORITY = 10.0
# IK limits of the wrist roll and pitch joints (arm joints 6 and 7), tighter than the model's
# +-1.5 rad: beyond about +-0.75 rad the palm collides with the arm's own wrist link
# (robot0_<r|l>_hand_yaw), so the joint stops there and the IK would chase an unreachable
# solution. A +-0.65 rad box is free of self-contact on both arms
# (xsteer-agent/probes/gr1_wrist_sweep.py).
WRIST_LIMIT_RAD = 0.65
WRIST_JOINTS = (5, 6)
# Hand commands (measured order: pinky, ring, middle, index, thumb bend, thumb rotation):
# c >= 0 bends that finger to about c rad, c <= 0 keeps it straight (joint ranges start at
# 0 = straight), so c = 1 is a fist.
HAND_CLOSED_RAD = 1.0
THUMB_ROTATION = 5  # command index held at THUMB_OPPOSED
# Scripted grasps with the true object pose (xsteer-agent/probes/gr1_scripted_grasp.py, test
# only): with the thumb held opposite the fingers the hand lifted an apricot 6.7 cm (0 when the
# thumb swept in while closing), a beet 4.7 cm (0), a potato 10.5 cm (8.9); a can 9.7 cm and a
# bottle 9.5 cm either way.
THUMB_OPPOSED = 1.0
# Hand qpos order: thumb rotation, thumb pitch, thumb distal, index x2, middle x2, ring x2,
# pinky x2. The measured opening reads all but the thumb rotation, which stays put.
HAND_QPOS_FINGERS = slice(1, 11)


def _quat_wxyz_to_mat(q):
    w, x, y, z = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _mat_to_quat_wxyz(m):
    m = np.asarray(m, dtype=np.float64)
    trace = np.trace(m)
    if trace > 0:
        s = 2.0 * np.sqrt(trace + 1.0)
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(m)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2.0 * np.sqrt(1.0 + m[i, i] - m[j, j] - m[k, k])
        q = np.empty(4)
        q[0] = (m[k, j] - m[j, k]) / s
        q[1 + i] = 0.25 * s
        q[1 + j] = (m[j, i] + m[i, j]) / s
        q[1 + k] = (m[k, i] + m[i, k]) / s
    q = np.asarray(q, dtype=np.float64)
    q /= np.linalg.norm(q)
    return q if q[0] >= 0 else -q


def _rotation_vector(m):
    """Axis * angle of rotation matrix m."""
    cos = np.clip((np.trace(m) - 1) / 2, -1.0, 1.0)
    angle = np.arccos(cos)
    if angle < 1e-9:
        return np.zeros(3)
    axis = np.array([m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1]])
    if np.sin(angle) < 1e-6:  # near a half turn
        diag = np.clip((np.diag(m) + 1) / 2, 0, None)
        axis = np.sqrt(diag) * np.where(axis >= 0, 1, -1)
        return axis / np.linalg.norm(axis) * angle
    return axis / (2 * np.sin(angle)) * angle


def _rotation_matrix(vector):
    angle = np.linalg.norm(vector)
    if angle < 1e-12:
        return np.eye(3)
    k = vector / angle
    cross = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * cross @ cross


def _step_towards(current, goal, limit):
    """`current` moved towards `goal`, every joint by at most `limit` (along a straight line)."""
    delta = np.asarray(goal, dtype=np.float64) - current
    largest = float(np.max(np.abs(delta))) if delta.size else 0.0
    return current + (delta * (limit / largest) if largest > limit else delta)


def _reached(errors, tolerance=IK_TOLERANCE) -> bool:
    return all(pos < tolerance[0] and rot < tolerance[1] for pos, rot in errors.values())


def _accepted(errors) -> bool:
    return _reached(errors, ACCEPT_TOLERANCE)


def _ik_limits(model_range):
    limits = np.array(model_range, dtype=np.float64)
    for joint in WRIST_JOINTS:
        limits[joint, 0] = max(limits[joint, 0], -WRIST_LIMIT_RAD)
        limits[joint, 1] = min(limits[joint, 1], WRIST_LIMIT_RAD)
    return limits


def _bounded_step(jac, error, q, limits):
    """Damped least-squares joint step that keeps q inside its limits.

    min |J dq - e|^2 + damping^2 |dq|^2 subject to the joint limits, as a small QP (quadprog), so
    a joint at its limit no longer stalls the others (as mink's ConfigurationLimit does).
    """
    import quadprog

    n = len(q)
    hessian = jac.T @ jac + IK_DAMPING**2 * np.eye(n)
    lower, upper = limits[:, 0] - q, limits[:, 1] - q
    constraints = np.hstack([np.eye(n), -np.eye(n)])
    bounds = np.r_[np.minimum(lower, 0.0), -np.maximum(upper, 0.0)]
    try:
        return quadprog.solve_qp(hessian, jac.T @ error, constraints, bounds)[0]
    except ValueError:  # numerically infeasible: fall back to the clipped step
        step = jac.T @ np.linalg.solve(jac @ jac.T + IK_DAMPING**2 * np.eye(len(error)), error)
        return np.clip(step, lower, upper)


def hand_command(opening: float) -> np.ndarray:
    """The six Fourier hand commands for an opening in [0, 1] (1 = open)."""
    command = np.full(6, HAND_CLOSED_RAD * (1.0 - float(np.clip(opening, 0.0, 1.0))))
    command[THUMB_ROTATION] = THUMB_OPPOSED
    return command


def hand_opening(hand_qpos) -> float:
    """Measured opening in [0, 1] from the hand's 11 joint positions (1 = straight fingers)."""
    bend = np.mean(np.asarray(hand_qpos, dtype=np.float64)[HAND_QPOS_FINGERS])
    return float(np.clip(1.0 - bend / HAND_CLOSED_RAD, 0.0, 1.0))


JOINT_EMBODIMENT = Embodiment(
    # `<arm>_gripper` is the six Fourier hand commands: finger joint position targets in rad,
    # in [-3, 3] like the teleoperated demos. The simulator holds each finger drive to its
    # joint range (0 to 1.22-1.74 rad), so 1 only half-closes the hand; about 1.7 closes it.
    arms=[ArmSpec(name=arm, arm_dof=7, ee_dof=6) for arm in ("left", "right")],
    cameras={"head": CAMERA},
    action_types=["joint", "ee"],
    control_hz=20.0,
    ee_frame="eef pose of each arm relative to the robot base (robot0_base_to_<arm>_eef)",
    extra_state={"waist_joint_pos": 3, "left_hand_qpos": 11, "right_hand_qpos": 11},
    extra_action={"waist_joint_pos": 3},  # absolute; left out, the waist holds its target
)
EE_EMBODIMENT = Embodiment(
    # `<arm>_gripper` is one hand opening in [0, 1], 1 = open.
    arms=[ArmSpec(name=arm, arm_dof=7, ee_dof=1) for arm in ("left", "right")],
    cameras={"head": CAMERA},
    action_types=["ee"],
    control_hz=20.0,
    ee_frame=(
        "grasp point of each hand (palm-frame grasp centre, raw/replay.py GRASP_CENTER_PALM_M) "
        "with the orientation of its eef body, xyz + wxyz in the robot-base frame"
    ),
    extra_state={"waist_joint_pos": 3, "left_hand_qpos": 11, "right_hand_qpos": 11},
)


class RoboCasaGR1PolicyIO(PolicyIO):
    embodiment = JOINT_EMBODIMENT
    success_every_step = True

    # End-to-end harness (orientation "axes"), in the frame of ee_pose's orientation (the arm's
    # robot0_<arm>_eef body): the fingers point along -z and curl towards -x, the side the palm
    # faces, on both hands (measured: open fingertips 0.13 m along the approach; closing moves
    # them out of the palm; xsteer-agent/probes/gr1_hand_probe.py, gr1_frames_probe.py). The
    # grasp point is already in ee_pose (no tcp_offset).
    gripper_axes = ((0.0, 0.0, -1.0), (-1.0, 0.0, 0.0))
    gripper_symmetric = False  # a hand: closing reversed turns the palm the other way
    e2e_frame = "the robot-base frame (x forward, y to the robot's left, z up; fixed in the room)"
    e2e_hand = {
        "description": (
            "Each arm ends in a five-fingered hand whose thumb stays turned opposite the fingers. "
            "gripper=close curls the fingers and bends the thumb into a fist (a power grasp "
            "around the grasp point, which lies about 9 cm beyond the "
            "wrist and 7 cm out from the palm); gripper=open straightens them. The wrists bend "
            "only about 37 degrees each way, so not every hand orientation can be reached at "
            "every point; such a move stops at the nearest pose it can reach and says how far "
            "off it is. Targets are in a frame fixed to the room: when a hand cannot reach its "
            "target with the arm alone, the robot also turns or bends its waist and keeps the "
            "other hand where it is; the waist goes back to its start pose as soon as both hands "
            "can reach their targets without it. The head camera is on the torso, so the view "
            "turns with the waist; body.waist_deg in every reply says how far the waist is from "
            "its start pose. A closed hand keeps its orientation: if a move cannot reach its "
            "target with that orientation, it stops short rather than tilting the hand."
        ),
        "closing": (
            "unit vector out of the palm, the side the fingers curl towards when the hand closes"
        ),
    }

    def __init__(self, adapter):
        super().__init__(adapter)
        self.action_type = "joint"
        self._kinematics = None  # (env, model, scratch data, arm joint addresses) of this env
        self._goal: tuple[bytes, dict[str, np.ndarray]] | None = None  # (targets, IK solution)
        self._neutral_waist = None  # the waist at the episode start, where it returns when it can
        self._commanded: dict[str, np.ndarray] = {}  # part -> joint targets last sent
        self._cameras = True
        self._frame = None

    def use_action_type(self, action_type: str) -> None:
        super().use_action_type(action_type)
        self.action_type = action_type
        self.embodiment = EE_EMBODIMENT if action_type == "ee" else JOINT_EMBODIMENT

    def native_step_limit(self) -> int | None:
        """Upstream's 720-step evaluation horizon; Composition entries get 360 per subtask."""
        entry = getattr(self.adapter, "entry", None)
        if entry is None:
            return None
        if getattr(entry.split, "value", entry.split) == "composition":
            return max(NATIVE_HORIZON, STEPS_PER_SUBTASK * len(entry.reference_plan or []))
        return NATIVE_HORIZON

    # ---------------------------------------------------------------- observation

    def standard_observation(self, obs):
        joints = obs["robot0_joint_pos"]
        state = {"waist_joint_pos": joints[JOINTS["waist"]]}
        for arm in ("left", "right"):
            state[f"{arm}_joint_pos"] = joints[JOINTS[arm]]
            state[f"{arm}_hand_qpos"] = obs[f"robot0_{arm}_gripper_qpos"]
            pose = np.r_[
                obs[f"robot0_base_to_{arm}_eef_pos"], obs[f"robot0_base_to_{arm}_eef_quat"]
            ]
            if self.action_type == "ee":
                state[f"{arm}_ee_pose"] = self._to_grasp_point(arm, pose)
                state[f"{arm}_gripper"] = np.array([hand_opening(state[f"{arm}_hand_qpos"])])
            else:
                state[f"{arm}_ee_pose"] = pose
        return {"images": {"head": obs[f"{CAMERA}_image"]}, "state": state}

    @staticmethod
    def _to_grasp_point(arm, pose):
        """eef site position + eef body orientation -> grasp point, same orientation.

        The site sits at the palm origin and the palm is rigidly fixed to the eef body, so the
        palm-frame grasp centre is a fixed offset in the eef body frame (GRASP_OFFSET_EEF).
        """
        pose = np.asarray(pose, dtype=np.float64)
        return np.r_[pose[:3] + _quat_wxyz_to_mat(pose[3:]) @ GRASP_OFFSET_EEF[arm], pose[3:]]

    # ---------------------------------------------------------------- action

    def action_from_standard(self, action):
        # Start from the hold action so that parts the policy does not command stay put.
        native = self.adapter.noop_action()
        split = self.adapter.env.robots[0].composite_controller._action_split_indexes
        if self.action_type == "ee":
            targets = {arm: action[f"{arm}_ee_pose"] for arm in HANDS}
            closed = {arm: float(action[f"{arm}_gripper"][0]) < CLOSED_BELOW for arm in HANDS}
            for part, q in self._joint_targets(targets, closed).items():
                native[slice(*split[part])] = q
            for arm in HANDS:
                native[slice(*split[f"{arm}_gripper"])] = hand_command(action[f"{arm}_gripper"][0])
            return native
        for arm in ("left", "right"):
            native[slice(*split[arm])] = action[f"{arm}_joint_pos"]
            native[slice(*split[f"{arm}_gripper"])] = np.clip(action[f"{arm}_gripper"], -3, 3)
        if "waist_joint_pos" in action:
            native[slice(*split["torso"])] = action["waist_joint_pos"]
        return native

    def _setup_kinematics(self):
        import mujoco

        env = self.adapter.env
        if self._kinematics is not None and self._kinematics[0] is env:
            return self._kinematics
        model = env.sim.model._model
        robot = env.robots[0]
        arms = {}
        for arm in HANDS:
            controller = robot.composite_controller.part_controllers[arm]
            joints = [model.joint(name) for name in controller.joint_names]
            arms[arm] = {
                "qpos": np.array([j.qposadr[0] for j in joints]),
                "dof": np.array([j.dofadr[0] for j in joints]),
                "range": _ik_limits(np.array([j.range for j in joints])),
                "site": robot.eef_site_id[arm],
                # the body whose orientation the observation reports (adapter._update_base_to_eef)
                "body": model.body(robot.robot_model.eef_name[arm]).id,
                "arm": arm,
            }
            self._check_grasp_offset(env, arm, arms[arm])
        waist = [
            model.joint(n) for n in robot.composite_controller.part_controllers["torso"].joint_names
        ]
        arms["torso"] = {
            "qpos": np.array([j.qposadr[0] for j in waist]),
            "dof": np.array([j.dofadr[0] for j in waist]),
            "range": np.array([j.range for j in waist], dtype=np.float64),
        }
        base = model.site(robot.robot_model.base.correct_naming("center")).id
        self._kinematics = (env, model, mujoco.MjData(model), arms, base)
        self._goal, self._commanded = None, {}
        self._neutral_waist = env.sim.data._data.qpos[arms["torso"]["qpos"]].copy()
        return self._kinematics

    def _check_grasp_offset(self, env, arm, spec):
        """GRASP_OFFSET_EEF must match this model (palm pose vs the eef body); 1 mm tolerance."""
        data = env.sim.data._data
        palm = self.adapter.palms[arm]
        rotation = data.xmat[spec["body"]].reshape(3, 3)
        grasp = data.xpos[palm] + data.xmat[palm].reshape(3, 3) @ GRASP_CENTER_PALM_M[arm]
        offset = rotation.T @ (grasp - data.site_xpos[spec["site"]])
        if np.linalg.norm(offset - GRASP_OFFSET_EEF[arm]) > 1e-3:
            raise RuntimeError(f"{arm} grasp offset is {offset}, expected {GRASP_OFFSET_EEF[arm]}")

    def e2e_body_state(self) -> dict:
        """Reply field `body`: the waist's turn from its start pose (the camera turns with it)."""
        env, _, _, chains, _ = self._setup_kinematics()
        waist = env.sim.data._data.qpos[chains["torso"]["qpos"]] - self._neutral_waist
        return {
            "waist_deg": {
                name: round(float(np.degrees(v)), 1)
                for name, v in zip(("yaw_left", "pitch_forward", "roll"), waist, strict=True)
            }
        }

    def _joint_targets(self, targets, closed=None):
        """This step's joint targets {torso, left, right} heading for both hands' targets.

        The waist steps towards its solution at WAIST_STEP_RAD. Whenever the measured waist is
        not at its solution (it is moving, or sags under the arms' load: about 1.4 degrees of
        roll, 1 cm at the hand, gr1_waist_hold_probe.py), each arm is re-solved every step for
        its own target at the waist expected after the step (the new command plus the present
        tracking error), so a hand that is to stay where it is (holding
        something, say) keeps its pose instead of swinging along a joint-space line. Each arm
        then steps towards its solution at JOINT_STEP_RAD.
        """
        env, model, scratch, chains, base = self._setup_kinematics()
        data = env.sim.data._data
        parts = ("torso", *HANDS)
        key = b"".join(np.round(np.asarray(targets[a], np.float64), 6).tobytes() for a in HANDS)
        if self._goal is None or self._goal[0] != key:
            measured = {part: data.qpos[chains[part]["qpos"]].copy() for part in parts}
            weights = {
                arm: HELD_ROTATION_WEIGHT if (closed or {}).get(arm) else ROTATION_WEIGHT
                for arm in HANDS
            }
            solution = self._solve(targets, measured, closed)
            self._goal = (key, solution, self._world_tasks(targets), weights)
            self._commanded = measured
        _, goal, tasks, _ = self._goal
        waist = _step_towards(self._commanded["torso"], goal["torso"], WAIST_STEP_RAD)
        arm_goals = {arm: goal[arm] for arm in HANDS}
        # Where the waist will be after this step: the new command plus its tracking error now.
        measured_waist = data.qpos[chains["torso"]["qpos"]]
        expected_waist = waist + (measured_waist - self._commanded["torso"])
        if np.max(np.abs(expected_waist - goal["torso"])) > WAIST_SETTLED_RAD:
            scratch.qpos[:] = data.qpos
            scratch.qpos[chains["torso"]["qpos"]] = expected_waist
            for arm in HANDS:
                start = {arm: self._commanded[arm]}  # continuity: from where the arm is
                solved, _ = self._descend([arm], start, {arm: tasks[arm]}, self._goal[3][arm])
                arm_goals[arm] = solved[arm]
        self._commanded["torso"] = waist
        for arm in HANDS:
            self._commanded[arm] = _step_towards(
                self._commanded[arm], arm_goals[arm], JOINT_STEP_RAD
            )
        return {part: self._commanded[part].copy() for part in parts}

    def _world_tasks(self, targets):
        """arm -> (grasp point goal, eef body rotation goal) in the world frame."""
        import mujoco

        env, model, scratch, chains, base = self._kinematics
        scratch.qpos[:] = env.sim.data._data.qpos
        mujoco.mj_kinematics(model, scratch)
        base_pos = scratch.site_xpos[base].copy()
        base_rot = scratch.site_xmat[base].reshape(3, 3).copy()
        return {
            arm: (
                base_pos + base_rot @ np.asarray(targets[arm][:3], dtype=np.float64),
                base_rot @ _quat_wxyz_to_mat(targets[arm][3:]),
            )
            for arm in HANDS
        }

    def _solve(self, targets, start, closed=None):
        """Joint positions {torso, left, right} putting each grasp point at its target.

        The first that reaches (ACCEPT_TOLERANCE) is taken; an arm that stalls tries
        IK_RESTARTS seeds near its joints:
        1. both arms alone with the waist back at its start pose (2026-11-28: the waist had
           turned 40-60 degrees in nearly every episode, taking the head camera with it, and
           never came back);
        2. both arms alone with the waist where it is;
        3. waist and both arms together, a hand already at its target having HELD_PRIORITY
           (the wrists bend only +-37 degrees, and a grasp often needs the waist for its
           orientation: without it the scripted grasps failed);
        4. unreachable: an open hand gets the waist solve refined position first
           (UNREACHABLE_ROTATION_WEIGHT); if a closed hand falls short, both arms keep the
           waist where it is and a closed hand its orientation (HELD_ROTATION_WEIGHT), stopping
           short, since a tilting fist lets the object slide out.
        """
        env, model, scratch, chains, base = self._kinematics
        tasks = self._world_tasks(targets)
        rng = np.random.default_rng(0)
        closed = closed or {}
        loose = {
            arm: HELD_ROTATION_WEIGHT if closed.get(arm) else UNREACHABLE_ROTATION_WEIGHT
            for arm in HANDS
        }

        def arms_alone(waist, weights=None):
            scratch.qpos[:] = env.sim.data._data.qpos
            scratch.qpos[chains["torso"]["qpos"]] = waist
            solution, errors = dict(start, torso=np.asarray(waist, dtype=np.float64).copy()), {}
            for arm in HANDS:
                if weights is None:
                    q, e = self._search([arm], solution, {arm: tasks[arm]}, rng, perturb=[arm])
                else:
                    q, e = self._descend([arm], solution, {arm: tasks[arm]}, weights[arm])
                solution[arm], errors[arm] = q[arm], e[arm]
            return solution, errors

        neutral = self._neutral_waist
        moved = neutral is not None and np.max(np.abs(start["torso"] - neutral)) > WAIST_SETTLED_RAD
        waists = [neutral, start["torso"]] if moved else [start["torso"]]
        exact = [arms_alone(w) for w in waists]
        for solution, errors in exact:
            if _accepted(errors):
                return solution
        here, errors = exact[-1]
        short = [arm for arm in HANDS if not _accepted({arm: errors[arm]})]
        scratch.qpos[:] = env.sim.data._data.qpos
        at_start = self._pose_errors(start, tasks)
        priority = {arm: HELD_PRIORITY if _accepted({arm: at_start[arm]}) else 1.0 for arm in HANDS}
        parts = ["torso", *HANDS]
        q, errors = self._search(
            parts, here, tasks, rng, perturb=["torso", *short], priority=priority
        )
        if _accepted(errors):
            return q
        if any(closed.get(arm) for arm in short):
            # Keep a closed hand's orientation (and the waist): stop short instead of tilting.
            result, _ = arms_alone(start["torso"], loose)
            return result
        q, _ = self._descend(parts, q, tasks, UNREACHABLE_ROTATION_WEIGHT, priority)
        return q

    def _pose_errors(self, joints, tasks):
        """Each arm's (metres, radians) error at `joints` (all three parts)."""
        _, errors = self._descend(["torso", *HANDS], joints, tasks, iterations=0)
        return errors

    def _search(self, parts, start, tasks, rng, perturb, priority=None):
        """Descend from `start`, then from seeds perturbing `perturb`; the best result."""
        best = None
        for attempt in range(1 + IK_RESTARTS):
            seed = dict(start)
            if attempt:
                for part in perturb:
                    # small perturbations first: prefer a solution near the current joints
                    spread = IK_RESTART_NOISE_RAD * attempt / IK_RESTARTS
                    noise = rng.normal(0, spread, len(seed[part]))
                    seed[part] = seed[part] + noise
            q, errors = self._descend(parts, seed, tasks, priority=priority)
            cost = sum(
                (priority or {}).get(arm, 1.0) * (e[0] + ROTATION_WEIGHT * e[1])
                for arm, e in errors.items()
            )
            if best is None or cost < best[2]:
                best = (q, errors, cost)
            if _reached(errors):
                break
        return best[0], best[1]

    def _descend(
        self, parts, start, tasks, weight=ROTATION_WEIGHT, priority=None, iterations=IK_ITERATIONS
    ):
        """Damped least squares over `parts` (joint limits kept) towards every task.

        tasks: arm -> (grasp point goal, eef body rotation goal), world frame; priority: arm ->
        weight of its rows (default 1). Returns the joints of every part and each arm's
        (metres, radians) error there.
        """
        import mujoco

        env, model, scratch, chains, base = self._kinematics
        qpos = np.concatenate([chains[p]["qpos"] for p in parts])
        dof = np.concatenate([chains[p]["dof"] for p in parts])
        limits = np.vstack([chains[p]["range"] for p in parts])
        q = np.clip(np.concatenate([start[p] for p in parts]), limits[:, 0], limits[:, 1])
        jacp, jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
        for iteration in range(iterations + 1):
            scratch.qpos[qpos] = q
            mujoco.mj_kinematics(model, scratch)
            errors, poses = {}, {}
            for arm, (goal_pos, goal_rot) in tasks.items():
                spec = chains[arm]
                rotation = scratch.xmat[spec["body"]].reshape(3, 3)
                position = scratch.site_xpos[spec["site"]] + rotation @ GRASP_OFFSET_EEF[arm]
                poses[arm] = (
                    goal_pos - position,
                    _rotation_vector(goal_rot @ rotation.T),
                    position,
                )
                errors[arm] = (
                    float(np.linalg.norm(poses[arm][0])),
                    float(np.linalg.norm(poses[arm][1])),
                )
            if _reached(errors) or iteration == iterations:
                break
            mujoco.mj_comPos(model, scratch)
            rows, residual = [], []
            for arm, (error_pos, error_rot, position) in poses.items():
                mujoco.mj_jac(model, scratch, jacp, jacr, position, chains[arm]["body"])
                gain = (priority or {}).get(arm, 1.0)
                rows += [gain * jacp[:, dof], gain * weight * jacr[:, dof]]
                residual += [gain * error_pos, gain * weight * error_rot]
            step = _bounded_step(np.vstack(rows), np.concatenate(residual), q, limits)
            largest = float(np.max(np.abs(step)))
            if largest > IK_MAX_ITERATION_RAD:
                step = step * (IK_MAX_ITERATION_RAD / largest)
            q = q + step
        result, offset = dict(start), 0
        for part in parts:
            size = len(chains[part]["qpos"])
            result[part] = q[offset : offset + size].copy()
            offset += size
        return result, errors

    # --------------------------------------------- optional end-to-end speed-up hooks

    def set_cameras(self, enabled: bool) -> None:
        """Render the head camera on the following steps or not.

        An end-to-end move only shows the frame after it; the 1280x800 OSMesa render is most of
        a control step. While off, the adapter's observation repeats the last frame.
        """
        self._cameras = enabled
        if enabled:
            self.adapter.__dict__.pop("frame", None)
            return
        env, last = self._frame or (None, None)
        if env is not self.adapter.env:  # nothing refreshed yet in this episode
            last = type(self.adapter).frame(self.adapter)
        self.adapter.frame = lambda: last  # instance attribute, removed when re-enabled

    def refresh_observation(self) -> dict:
        """The current native observation without stepping (after `set_cameras(True)`)."""
        env = self.adapter.env
        obs = self.adapter._policy_obs(env._get_observations(force_update=True))
        self._frame = (env, obs[f"{CAMERA}_image"])
        return obs


def _grasp_offset_eef() -> dict[str, np.ndarray]:
    """GRASP_CENTER_PALM_M in the eef body frame (robot0_<arm>_eef), from the eef site.

    Measured: the palm is rigidly attached to the eef body, its origin is the eef site, and its
    axes are the eef body's (-y, x, z) on the left and (y, -x, z) on the right
    (xsteer-agent/probes/gr1_frames_probe.py). _check_grasp_offset re-checks it on every model.
    """
    palm_in_eef = {
        "left": np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
        "right": np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
    }
    return {arm: palm_in_eef[arm] @ np.asarray(GRASP_CENTER_PALM_M[arm]) for arm in HANDS}


GRASP_OFFSET_EEF = _grasp_offset_eef()
