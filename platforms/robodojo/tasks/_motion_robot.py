"""Shared physical robot controls: native IK, continuous joints and adapter.step.

No task assets, goals, success predicates or reference trajectories live here.
"""

import numpy as np

from platforms.robodojo.adapter import TCP_OFFSET_LINK6_X_M


class ExpertFailure(RuntimeError):
    pass


def pose_matrix(pose):
    from transforms3d.quaternions import quat2mat

    matrix = np.eye(4)
    matrix[:3, :3] = quat2mat(pose[3:])
    matrix[:3, 3] = pose[:3]
    return matrix


def matrix_pose(matrix):
    from transforms3d.quaternions import mat2quat

    return np.r_[matrix[:3, 3], mat2quat(matrix[:3, :3])]


def continuous_joint_solution(solution, reference, limits):
    """Choose equivalent revolute angles within the original joint limits."""
    solution = np.asarray(solution, dtype=float)
    reference = np.asarray(reference, dtype=float)
    limits = np.asarray(limits, dtype=float)
    result = solution.copy()
    for j, angle in enumerate(solution):
        candidates = angle + 2 * np.pi * np.arange(-2, 3)
        allowed = candidates[(candidates >= limits[j, 0]) & (candidates <= limits[j, 1])]
        if not len(allowed):
            raise ExpertFailure(f"IK joint {j} has no equivalent angle within native limits")
        result[j] = allowed[np.argmin(np.abs(allowed - reference[j]))]
    return result


class RobotController:
    def object(self, label):
        return pose_matrix(self.adapter.privileged_state().object_pose[label])

    def tcp(self):
        return pose_matrix(self.adapter.privileged_state().ee_pose[self.arm])

    def command(self, action):
        if self.steps >= self.env.step_lim - 2:
            raise ExpertFailure(f"Native action budget reached during {self.phase}")
        if self.env.end_flag[0]:
            if self.adapter.check_success(self.entry)["success"]:
                return
            raise ExpertFailure(f"Native episode ended during {self.phase}")
        self.action = np.asarray(action).copy()
        self.adapter.step(self.action)
        self.steps += 1
        self.record(self.phase, self.action.copy())

    def hold(self, n):
        for _ in range(n):
            self.command(self.action)

    def ik(self, tcp_matrix):
        # Native IK targets link6, whereas this controller specifies physical TCP poses.
        target = tcp_matrix.copy()
        target[:3, 3] -= target[:3, :3] @ np.array([TCP_OFFSET_LINK6_X_M, 0, 0])
        result = self.rm.solve_ik(matrix_pose(target).tolist(), 0, self.robot, trans="world")
        if result["status"] != "Success":
            raise ExpertFailure(
                f"IK failed during {self.phase}: {matrix_pose(tcp_matrix).tolist()}"
            )
        return np.asarray(result["joint_value"], dtype=float)

    def move_joints(self, target, *, frames=None, max_delta=0.09):
        start = self.action.copy()
        if frames is None:
            frames = max(10, int(np.ceil(np.abs(target - start).max() / max_delta)))
        for t in np.linspace(0, 1, frames + 1)[1:]:
            s = t * t * (3 - 2 * t)
            self.command(start * (1 - s) + target * s)

    def move_tcp(self, target, *, frames=None, translation_step=0.008):
        from scipy.spatial.transform import Rotation, Slerp

        start = self.tcp()
        rotations = Rotation.from_matrix([start[:3, :3], target[:3, :3]])
        angle = (rotations[0].inv() * rotations[1]).magnitude()
        distance = np.linalg.norm(target[:3, 3] - start[:3, 3])
        if frames is None:
            frames = max(4, int(np.ceil(distance / translation_step)), int(np.ceil(angle / 0.12)))
        slerp = Slerp([0, 1], rotations)
        for t in np.linspace(0, 1, frames + 1)[1:]:
            transform = np.eye(4)
            transform[:3, :3] = slerp(t).as_matrix()
            transform[:3, 3] = start[:3, 3] * (1 - t) + target[:3, 3] * t
            action = self.action.copy()
            action[self.offset : self.offset + 6] = self.ik(transform)
            self.command(action)
        self.hold(2)


class BimanualController(RobotController):
    def select_arm(self, arm):
        self.arm = arm
        self.offset = 0 if arm == "left" else 7
        self.robot = self.rm.get_robot_by_arm_name(arm + "_arm")

    def command(self, action):
        # The taller detour can finish close to the budget. Once native success
        # is latched, redundant return-home/hold iterations must not report failure.
        if self.steps >= self.env.step_lim - 2 or self.env.end_flag[0]:
            if self.adapter.check_success(self.entry)["success"]:
                return
        super().command(action)

    def arm_tcp(self, arm):
        return pose_matrix(self.adapter.privileged_state().ee_pose[arm])

    def ik(self, tcp_matrix):
        entity = self.rm.robot_key[self.rm.robot_list.index(self.robot)]
        limits = entity.data.joint_pos_limits[0, self.robot.arm_joint_indices].cpu().numpy()
        reference = self.adapter.noop_action()[self.offset : self.offset + 6]
        measured_tcp = self.tcp()
        small_move = (
            np.linalg.norm(tcp_matrix[:3, 3] - measured_tcp[:3, 3]) < 0.03
            and np.linalg.norm(tcp_matrix[:3, :3] - measured_tcp[:3, :3]) < 0.3
        )
        for _ in range(8):
            solution = super().ik(tcp_matrix)
            continuous = continuous_joint_solution(solution, reference, limits)
            if not small_move or np.max(np.abs(continuous - reference)) < 1.0:
                break
            self.metrics["ik_discontinuous_branches_rejected"] = (
                self.metrics.get("ik_discontinuous_branches_rejected", 0) + 1
            )
        else:
            raise ExpertFailure("Native IK found no continuous branch for a small TCP movement")
        changed = int(np.count_nonzero(np.abs(continuous - solution) > np.pi))
        self.metrics["ik_equivalent_angle_wraps"] = (
            self.metrics.get("ik_equivalent_angle_wraps", 0) + changed
        )
        return continuous

    def move_both(self, targets, frames):
        from scipy.spatial.transform import Rotation, Slerp

        start = {arm: self.arm_tcp(arm) for arm in targets}
        rotations = {
            arm: Slerp([0, 1], Rotation.from_matrix([start[arm][:3, :3], goal[:3, :3]]))
            for arm, goal in targets.items()
        }
        selected = self.arm
        for t in np.linspace(0, 1, frames + 1)[1:]:
            action = self.action.copy()
            for arm, goal in targets.items():
                self.select_arm(arm)
                target = np.eye(4)
                target[:3, :3] = rotations[arm](t).as_matrix()
                target[:3, 3] = start[arm][:3, 3] * (1 - t) + goal[:3, 3] * t
                action[self.offset : self.offset + 6] = self.ik(target)
            self.select_arm(selected)
            self.command(action)
        self.hold(2)
