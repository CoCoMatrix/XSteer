"""GR1 (GR1ArmsAndWaistFourierHands) forward / inverse kinematics in plain numpy.

The kinematic chains robot base -> waist -> arm -> eef site of both arms are exported once from
the MuJoCo model (gr1_export_chain.py, run in the RoboCasa GR1 env) into gr1_chain.json and
replayed here with MuJoCo's own body / hinge composition (mj_kinematics), so neither training
(gr1_convert.py) nor the S1 server needs MuJoCo or robosuite. The definition is upstream
OpenWAM's EEF33 (openwam/dataloader/utils/gr1_kinematics.py): each arm's eef site pose in the
robot base frame as xyz + rot6d (first two columns of the rotation matrix), then the Fourier
hand's 6 values, waist 3 last:
    [L xyz3 rot6d6 hand6 | R xyz3 rot6d6 hand6 | waist3]
joint44 (NVIDIA LeRobot order, modality.json): left_arm 0-7, left_hand 7-13, right_arm 22-29,
right_hand 29-35, waist 41-44. IK follows upstream solve_eef33: damped least squares on both
arms together with the waist held at its target, joint limits clipped every iteration.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

CHAIN_FILE = Path(__file__).with_name("gr1_chain.json")
EEF33_DIM = 33
J44 = {
    "left_arm": slice(0, 7),
    "left_hand": slice(7, 13),
    "right_arm": slice(22, 29),
    "right_hand": slice(29, 35),
    "waist": slice(41, 44),
}
SIDES = ("left", "right")
ROT6D_DIMS = tuple(range(3, 9)) + tuple(range(18, 24))
UNIFY_MAP = ("0-8", "10-15", "34-42", "44-49", "68-70")  # upstream robocasa_gr1.yaml


# ------------------------------------------------------------------ rotation helpers


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ]
    )


def quat_to_mat(q):
    w, x, y, z = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def axis_angle_quat(axis, angle):
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    return np.r_[np.cos(angle / 2), np.sin(angle / 2) * axis]


def rot6d(mat):
    return np.concatenate([mat[:, 0], mat[:, 1]])


def rot6d_to_mat(r6):
    a = np.asarray(r6[:3], dtype=np.float64)
    a = a / max(np.linalg.norm(a), 1e-9)
    b = np.asarray(r6[3:6], dtype=np.float64)
    b = b - a * np.dot(a, b)
    b = b / max(np.linalg.norm(b), 1e-9)
    return np.stack([a, b, np.cross(a, b)], axis=1)


def mat_to_rotvec(m):
    angle = float(np.arccos(np.clip((np.trace(m) - 1.0) * 0.5, -1.0, 1.0)))
    if angle < 1e-9:
        return np.zeros(3)
    if np.pi - angle < 1e-6:
        vals, vecs = np.linalg.eigh((m + np.eye(3)) * 0.5)
        return vecs[:, int(np.argmax(vals))] * angle
    axis = np.array([m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1]])
    return axis / (2.0 * np.sin(angle)) * angle


# ------------------------------------------------------------------------ chain


class GR1Kinematics:
    """FK / IK of both GR1 arms over the exported chains (gr1_chain.json)."""

    def __init__(self, chain_file=CHAIN_FILE):
        data = json.loads(Path(chain_file).read_text())
        self.chains = data["chains"]  # side -> [{pos, quat, joints: [{axis, pos, var, ref}]}]
        self.sites = data["sites"]  # side -> {pos, quat} in the last body
        self.limits = {k: np.asarray(v, dtype=np.float64) for k, v in data["limits"].items()}

    def site_pose(self, side, q):
        """q: {"waist": (3,), "<side>_arm": (7,)} -> (pos (3,), rot (3, 3)) in the base frame."""
        pos, quat = np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0])
        for body in self.chains[side]:
            pos = pos + quat_to_mat(quat) @ np.asarray(body["pos"])
            quat = quat_mul(quat, body["quat"])
            for j in body["joints"]:
                part, idx = j["var"]
                anchor = pos + quat_to_mat(quat) @ np.asarray(j["pos"])
                quat = quat_mul(quat, axis_angle_quat(j["axis"], q[part][idx] - j["ref"]))
                pos = anchor - quat_to_mat(quat) @ np.asarray(j["pos"])
        site = self.sites[side]
        rot = quat_to_mat(quat)
        return pos + rot @ np.asarray(site["pos"]), rot @ quat_to_mat(site["quat"])

    def eef33(self, left_arm, left_hand, right_arm, right_hand, waist) -> np.ndarray:
        q = {"left_arm": left_arm, "right_arm": right_arm, "waist": waist}
        parts = []
        for side, hand in (("left", left_hand), ("right", right_hand)):
            p, r = self.site_pose(side, q)
            parts += [p, rot6d(r), np.asarray(hand, dtype=np.float64).reshape(6)]
        parts.append(np.asarray(waist, dtype=np.float64).reshape(3))
        return np.concatenate(parts)

    def joint44_to_eef33(self, joints) -> np.ndarray:
        """(T, 44) NVIDIA joint44 rows -> (T, 33) EEF33 (float32)."""
        joints = np.asarray(joints, dtype=np.float64).reshape(-1, 44)
        out = [
            self.eef33(
                *(
                    row[J44[k]]
                    for k in ("left_arm", "left_hand", "right_arm", "right_hand", "waist")
                )
            )
            for row in joints
        ]
        return np.asarray(out, dtype=np.float32)

    # ------------------------------------------------------------------------ IK

    def solve(
        self,
        target,
        seed_arms,
        *,
        iterations=80,
        damping=0.03,
        max_step=0.12,
        pos_tol=2e-3,
        rot_tol=2e-2,
    ):
        """EEF33 target -> ({"left_arm", "right_arm"}, converged, pos_err, rot_err).

        Upstream solve_eef33: both arms at once, waist fixed at the target's waist, damped
        least squares with a numeric Jacobian, step capped at max_step rad, limits clipped.
        seed_arms: {"left_arm", "right_arm"} to start from (the current joints)."""
        t = np.asarray(target, dtype=np.float64).reshape(EEF33_DIM)
        want = {
            "left": (t[0:3], rot6d_to_mat(t[3:9])),
            "right": (t[15:18], rot6d_to_mat(t[18:24])),
        }
        q = {
            "waist": t[30:33].copy(),
            "left_arm": np.asarray(seed_arms["left_arm"], dtype=np.float64).copy(),
            "right_arm": np.asarray(seed_arms["right_arm"], dtype=np.float64).copy(),
        }
        arms = ("left_arm", "right_arm")

        def error(qq):
            errs, pe, re = [], [], []
            for side in SIDES:
                p, r = self.site_pose(side, qq)
                ep, er = want[side][0] - p, mat_to_rotvec(want[side][1] @ r.T)
                errs += [ep, er]
                pe.append(np.linalg.norm(ep))
                re.append(np.linalg.norm(er))
            return np.concatenate(errs), max(pe), max(re)

        e, pe, re = error(q)
        converged = False
        for _ in range(iterations):
            if pe <= pos_tol and re <= rot_tol:
                converged = True
                break
            jac = np.zeros((12, 14))
            for a, arm in enumerate(arms):
                for i in range(7):
                    dq = {k: v.copy() for k, v in q.items()}
                    dq[arm][i] += 1e-6
                    # error = target - current, so d(current) = -d(error)
                    jac[:, a * 7 + i] = -(error(dq)[0] - e) / 1e-6
            step = jac.T @ np.linalg.solve(jac @ jac.T + damping**2 * np.eye(12), e)
            peak = float(np.max(np.abs(step)))
            if peak > max_step:
                step *= max_step / peak
            for a, arm in enumerate(arms):
                lo, hi = self.limits[arm][:, 0], self.limits[arm][:, 1]
                q[arm] = np.clip(q[arm] + step[a * 7 : a * 7 + 7], lo, hi)
            e, pe, re = error(q)
        else:
            converged = pe <= pos_tol and re <= rot_tol
        return {"left_arm": q["left_arm"], "right_arm": q["right_arm"]}, converged, pe, re


def hand6_from_qpos(qpos11) -> np.ndarray:
    """Fourier hand joint qpos (11, robosuite gripper order) -> the 6 LeRobot state values
    (robocasa gather_robot_observations: unformat_gripper_space [0, 1, 4, 6, 8, 10], reversed)."""
    return np.asarray(qpos11, dtype=np.float64).reshape(11)[[0, 1, 4, 6, 8, 10]][::-1]
