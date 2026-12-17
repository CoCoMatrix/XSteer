"""RoboTwin side of the policy evaluation interface (docs/specs/interfaces.md §6).

Action types:

- joint: the 14-value qpos vector RoboTwin's own policies send.
- ee: `<arm>_ee_pose` is the end link (fl_link6 / fr_link6) pose, xyz + wxyz, in the world
  frame, i.e. RoboTwin's own `endpose` observation. Upstream `take_action(action_type="ee")`
  plans with RRT / cuRobo, which checks collisions and so is not allowed for end-to-end
  models; here a purely kinematic IK (SAPIEN's Pinocchio model of the live articulation, only
  the commanded arm's six joints free) turns each pose into joint targets, and the adapter
  executes them as a qpos action.
"""

from __future__ import annotations

import re
from collections import Counter
from contextlib import contextmanager

import numpy as np

from xsteer.interface.policy_eval import ArmSpec, Embodiment, PolicyIO

ARMS = ("left", "right")
END_LINKS = {"left": "fl_link6", "right": "fr_link6"}
# RoboTwin's TCP ("tcp pose", the gripper centre) is gripper_bias = 0.12 m along the end link's x.
TCP_OFFSET_X_M = 0.12
# IK joint limits (rad) for joints 1-6 of either ARX5 arm. The bundled URDF says ±10 rad for all
# of them, which lets IK fold the arm into its base. These cover the joint targets RoboTwin's
# scripted solvers sent on nine entries across all five splits (2026-11-25: j2 >= -0.13,
# j3 >= -0.04, |j5| <= 1.58, j6 turning a full circle), with a small margin. j4 keeps the
# hardware's +1.6: beyond about +1.7 link5 hits link3 when j3 is near 0.
ARM_JOINT_LIMITS = np.array(
    [[-3.14, 3.14], [-0.2, 3.5], [-0.2, 3.2], [-1.75, 1.6], [-1.75, 1.75], [-6.3, 6.3]]
)
IK_SEGMENT_M = 0.01  # straight-line segment length for IK continuation
IK_SEGMENT_RAD = np.radians(5.0)
IK_MAX_JOINT_JUMP_RAD = 0.6  # per segment; more means IK switched branch
IK_TOLERANCE = (5e-4, np.radians(0.5))  # per-segment convergence (m, rad)


class RoboTwinPolicyIO(PolicyIO):
    embodiment = Embodiment(
        arms=[ArmSpec(name=arm, arm_dof=6, ee_dof=1) for arm in ARMS],
        cameras={"head": "head_camera", "left_wrist": "left_camera", "right_wrist": "right_camera"},
        action_types=["joint", "ee"],
        ee_frame=(
            "<arm>_ee_pose: RoboTwin's endpose, the end link (fl_link6 / fr_link6) pose in the "
            "world frame, xyz + wxyz, as `endpose` in RoboTwin data; the TCP is 0.12 m along "
            "the link x axis"
        ),
    )
    # End-to-end frontier models (xsteer/agents/e2e_harness.py) see and command the grasp point.
    tcp_offset = (TCP_OFFSET_X_M, 0.0, 0.0)
    # Gripper axes in the ee frame: approach = x (towards the fingertips), closing = y (the URDF's
    # finger joints 7/8 slide along +-y of the end link).
    gripper_axes = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    e2e_frame = "one fixed world frame shared by both arms (z points up)"
    # One RoboTwin step is a whole take_action: a time-parameterised move to the joint targets.
    steps_reach_target = True
    # A still take_action runs 50 physics steps; the Motion and Composition variants need 125
    # settled physics steps after release (tasks/motion_evidence.py, composition.py).
    settle_steps_after_finish = 3

    def __init__(self, adapter):
        super().__init__(adapter)
        self.action_type = "joint"
        # How `ee` actions run: "native" plans each target with RoboTwin's cuRobo (upstream's
        # ee evaluation; a whole move per step), "ik" solves it here and moves in joint space
        # (use_stepwise_ee, for the end-to-end harness).
        self.ee_mode = "native"
        self._ik = None  # (entity, pinocchio model) of the current environment
        self.last_ik: dict[str, dict] = {}
        self._contact_env = None  # environment whose evidence sampler records obstacle contacts
        self._contacts: Counter = Counter()

    def use_stepwise_ee(self) -> None:
        """Run `ee` actions through the stepwise IK below instead of the native planner."""
        self.ee_mode = "ik"

    def use_action_type(self, action_type: str) -> None:
        super().use_action_type(action_type)
        self.action_type = action_type

    # ---------------------------------------------------------------- observation

    def episode_over(self) -> bool:
        # The native take_action judges every physics step, then ignores further actions.
        env = getattr(self.adapter, "env", None)
        return env is not None and (
            bool(env.eval_success)
            or (env.step_lim is not None and env.take_action_cnt >= env.step_lim)
        )

    def standard_observation(self, obs):
        cameras = obs["observation"]
        joints = obs["joint_action"]
        state = {
            f"{arm}_{key}": np.atleast_1d(np.asarray(joints[f"{arm}_{part}"], dtype=float))
            for arm in ARMS
            for key, part in (("joint_pos", "arm"), ("gripper", "gripper"))
        }
        for arm in ARMS:
            pose = self._ee_pose(obs, arm)
            if pose is not None:
                state[f"{arm}_ee_pose"] = pose
        return {
            "images": {
                standard: cameras[native]["rgb"]
                for standard, native in self.embodiment.cameras.items()
                if native in cameras
            },
            "state": state,
        }

    def _ee_pose(self, obs, arm: str) -> np.ndarray | None:
        pose = (obs.get("endpose") or {}).get(f"{arm}_endpose")
        if pose is None and getattr(self.adapter, "env", None) is not None:
            pose = self._current_pose(arm)
        return None if pose is None else np.asarray(pose, dtype=float)

    # --------------------------------------------------------------------- action

    def action_from_standard(self, action):
        if f"{ARMS[0]}_ee_pose" in action and self.ee_mode == "native":
            # 16 values (per arm the endpose xyz + wxyz, then the gripper): RoboTwinAdapter.step
            # sends them to the native take_action('ee'), which plans with RoboTwin's own cuRobo
            # planner as upstream evaluation does.
            return np.concatenate(
                [
                    np.atleast_1d(action[f"{arm}_{key}"])
                    for arm in ARMS
                    for key in ("ee_pose", "gripper")
                ]
            )
        # Otherwise the 14-value qpos vector RoboTwinAdapter.step takes; ee_mode "ik" solves
        # each ee target here, one control step at a time (the end-to-end harness).
        if f"{ARMS[0]}_ee_pose" in action:
            joints = self._solve_ik({arm: action[f"{arm}_ee_pose"] for arm in ARMS})
            action = {**action, **{f"{arm}_joint_pos": joints[arm] for arm in ARMS}}
        return np.concatenate(
            [action[f"{arm}_{key}"] for arm in ARMS for key in ("joint_pos", "gripper")]
        )

    def _solve_ik(self, poses: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Joint targets reaching each arm's end-link pose; no collision checking.

        IK follows the straight line from the current pose to the target in small segments,
        each warm-started from the previous solution, so the arm stays on its current branch
        (the bundled URDF's ±10 rad limits would otherwise let it flip into the base). It
        stops at the last segment that solves inside ARM_JOINT_LIMITS without a joint jump:
        an unreachable target moves the arm as far as it can along the line, and `last_ik`
        says how far that got.
        """
        robot = self.adapter.env.robot
        entity = robot.left_entity
        if self._ik is None or self._ik[0] is not entity:
            self._ik = (entity, entity.create_pinocchio_model())
        model = self._ik[1]
        links = [link.name for link in entity.get_links()]
        active = entity.get_active_joints()
        qpos = np.asarray(entity.get_qpos(), dtype=float)
        root_inv = entity.get_root_pose().inv()
        result = {}
        for arm in ARMS:
            arm_joints = robot.left_arm_joints if arm == "left" else robot.right_arm_joints
            index = [active.index(joint) for joint in arm_joints]
            pose = np.asarray(poses[arm], dtype=float)
            start = self._current_pose(arm)
            if np.allclose(pose, start, atol=1e-6):
                result[arm] = qpos[index]  # holding still: keep the joints exactly
                self.last_ik.pop(arm, None)
                continue
            result[arm], self.last_ik[arm] = _follow_line(
                model, links.index(END_LINKS[arm]), root_inv, qpos, index, start, pose
            )
        return result

    def _current_pose(self, arm: str) -> np.ndarray:
        robot = self.adapter.env.robot
        return np.asarray(
            robot.get_left_ee_pose() if arm == "left" else robot.get_right_ee_pose(), dtype=float
        )

    # ------------------------------------------------------------------- episode

    def describe_last_move(self) -> dict | None:
        """IK notes for the harness reply: how much of the commanded line was reachable."""
        partial = {arm: note for arm, note in self.last_ik.items() if note["reached"] < 1.0}
        return partial or None

    def measured_gripper(self) -> dict[str, float]:
        """Each arm's measured finger opening in [0, 1] (e2e harness).

        The observation's gripper value is the drive target, which jumps to the command at
        once while the fingers take several take_action calls to follow.
        """
        robot = self.adapter.env.robot
        result = {}
        for arm in ARMS:
            entity = robot.left_entity if arm == "left" else robot.right_entity
            joint, scale, offset = (robot.left_gripper if arm == "left" else robot.right_gripper)[0]
            lo, hi = robot.left_gripper_scale if arm == "left" else robot.right_gripper_scale
            # The scale's closed end lies past the finger joint's limit; an empty closed
            # gripper should read 0.
            lo = max(lo, (float(joint.get_limits()[0][0]) - offset) / scale)
            qpos = float(entity.get_qpos()[entity.get_active_joints().index(joint)])
            target = (qpos - offset) / scale
            result[arm] = float(np.clip((target - lo) / (hi - lo), 0.0, 1.0))
        return result

    def native_step_limit(self) -> int | None:
        """The task's own take_action budget (step_lim, from the entry's step_budget)."""
        env = getattr(self.adapter, "env", None)
        limit = getattr(env, "step_lim", None)
        return int(limit) if limit else None

    def set_step_limit(self, steps: int) -> None:
        self.adapter.env.step_lim = int(steps)

    @contextmanager
    def continue_after_success(self):
        """Run one step without RoboTwin's own success stop (end-to-end harness only).

        Upstream take_action checks the task's success after every physics step, stops the
        motion there and ignores every later action. The harness judges success itself, so
        during its steps the task reports no success to take_action; the evidence the
        adapter's check_success reads is still sampled on every physics step.
        """
        env = self.adapter.env
        self.success_during_step = False
        if (
            getattr(self.adapter, "uses_final_success", False)
            or self.adapter.is_official_task(self.adapter.entry)
            or "history:pilot" in self.adapter.entry.factor_tags
        ):
            check = env.check_success

            def observe_native_success():
                if check():
                    self.success_during_step = True
                return False

            env.check_success = observe_native_success
        else:
            env.check_success = _never_done
        try:
            yield
        finally:
            del env.check_success  # the task's own method again

    def obstacle_contacts(self) -> dict[str, int] | None:
        """Bodies that touched a Motion obstacle since the last call (e2e diagnostics).

        Returns {body name: physics steps in contact}, or None when the task has no
        obstacles. Only the robot's links and the carried object (env.subject) count, the
        same bodies the Motion evaluator's obstacle_clear checks (motion_evidence.py); a
        drawer or another fixture touching an obstacle is not the model's contact. The
        subject is reported as "object:<name>" so body_part can tell it from the robot.
        The first call on a new environment hooks the task's per-physics-step evidence
        sampler, so contacts in the middle of a take_action are seen too. The harness logs
        these; the model is not told.
        """
        env = getattr(self.adapter, "env", None)
        obstacles = getattr(env, "obstacles", None)
        evidence = getattr(env, "evidence", None)
        if not obstacles or evidence is None:
            return None
        if self._contact_env is not env:
            self._contact_env, self._contacts = env, Counter()
            obstacle_ids = {o.actor.per_scene_id for o in obstacles}
            robot_ids = {
                link.entity.per_scene_id
                for arm in ("left", "right")
                for link in getattr(env.robot, arm + "_entity").get_links()
            }
            subject = getattr(env, "subject", None)
            subject_ids = _actor_ids(subject) if subject is not None else set()
            sample = evidence.sample
            contacts = self._contacts

            def sample_and_record():
                sample()
                for contact in env.scene.get_contacts():
                    ids = {b.entity.per_scene_id for b in contact.bodies}
                    if not ids & obstacle_ids:
                        continue
                    if not any(np.linalg.norm(q.impulse) > 1e-7 for q in contact.points):
                        continue
                    for body in contact.bodies:
                        sid = body.entity.per_scene_id
                        if sid in robot_ids:
                            contacts[body.entity.name] += 1
                        elif sid in subject_ids:
                            contacts["object:" + body.entity.name] += 1

            evidence.sample = sample_and_record
        found = dict(self._contacts)
        self._contacts.clear()
        return found

    @staticmethod
    def body_part(name: str) -> str:
        """gripper (end link, fingers, wrist camera), arm (links 1-5), object (the carried
        object, reported as "object:<name>") or other robot link."""
        if name.startswith("object:"):
            return "object"
        if re.fullmatch(r"f[lr]_link[678]", name) or name.endswith("_camera"):
            return "gripper"
        if re.fullmatch(r"f[lr]_link[1-5]", name):
            return "arm"
        return "other"


def _actor_ids(actor) -> set[int]:
    """Scene ids of a RoboTwin Actor or ArticulationActor (all links), as motion_evidence does."""
    if hasattr(actor.actor, "get_links"):
        return {link.entity.per_scene_id for link in actor.actor.get_links()}
    return {actor.actor.per_scene_id}


def _never_done() -> bool:
    return False


def _quat_slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    q0, q1 = q0 / np.linalg.norm(q0), q1 / np.linalg.norm(q1)
    dot = float(np.dot(q0, q1))
    if dot < 0:
        q1, dot = -q1, -dot
    if dot > 0.9995:
        q = q0 + t * (q1 - q0)
        return q / np.linalg.norm(q)
    theta = np.arccos(dot)
    return (np.sin((1 - t) * theta) * q0 + np.sin(t * theta) * q1) / np.sin(theta)


def _pose_gap(a, b) -> tuple[float, float]:
    """(metres, radians) between two sapien.Pose."""
    dq = abs(float(np.dot(np.asarray(a.q), np.asarray(b.q))))
    return float(np.linalg.norm(np.asarray(a.p) - np.asarray(b.p))), 2 * np.arccos(min(1.0, dq))


def _follow_line(model, link, root_inv, qpos, index, start, goal):
    """IK along the straight line start -> goal (world xyz + wxyz); returns (joints, note)."""
    import sapien

    angle = 2 * np.arccos(min(1.0, abs(float(np.dot(start[3:], goal[3:])))))
    distance = float(np.linalg.norm(goal[:3] - start[:3]))
    segments = max(1, int(np.ceil(max(distance / IK_SEGMENT_M, angle / IK_SEGMENT_RAD))))
    mask = np.zeros(len(qpos), dtype=int)
    mask[index] = 1
    q = qpos.copy()
    reached, why = 0.0, None
    for k in range(1, segments + 1):
        t = k / segments
        p = start[:3] + t * (goal[:3] - start[:3])
        target = root_inv * sapien.Pose(p, _quat_slerp(start[3:], goal[3:], t))
        solved, _, _ = model.compute_inverse_kinematics(
            link,
            target,
            initial_qpos=q,
            active_qmask=mask,
            eps=1e-5,
            max_iterations=200,
            dt=0.1,
            damp=1e-6,
        )
        solved = np.asarray(solved, dtype=float)
        joints = solved[index]
        if (joints < ARM_JOINT_LIMITS[:, 0]).any() or (joints > ARM_JOINT_LIMITS[:, 1]).any():
            why = "joint limit"
            break
        if np.abs(joints - q[index]).max() > IK_MAX_JOINT_JUMP_RAD:
            why = "singular or branch switch"
            break
        model.compute_forward_kinematics(solved)
        gap = _pose_gap(model.get_link_pose(link), target)
        if gap[0] > IK_TOLERANCE[0] or gap[1] > IK_TOLERANCE[1]:
            why = "out of reach"
            break
        q[index] = joints
        reached = t
    note = {"reached": round(reached, 2)}
    if why:
        note["stopped_by"] = why
    return q[index], note
