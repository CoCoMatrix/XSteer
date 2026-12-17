"""Orientation formats for frontier models: how a gripper orientation is written and read.

A gripper orientation is a rotation matrix R whose columns are the gripper's axes in the
world frame:

    R[:, 0] = approach  (from the wrist towards the fingertips)
    R[:, 1] = closing   (the direction along which the two fingers move)
    R[:, 2] = approach x closing

Formats (code -> fields):
    E  euler    roll, pitch, yaw in degrees, rotations about the fixed x, y, z axes in that order
                (R = Rz(yaw) Ry(pitch) Rx(roll)); singular at pitch = +-90 (approach straight
                up / down)
    Q  quat     qw, qx, qy, qz (unit quaternion)
    M  rot6d    r00, r10, r20, r01, r11, r21: the first two columns of R
    A  axes     approach = [x, y, z], closing = [x, y, z]: the same two columns, named
A parallel gripper is symmetric under a half turn about its approach axis, so
`angle_error(..., symmetric=True)` also accepts the flipped closing direction.
"""

from __future__ import annotations

import json
import math
import re
from typing import Any

import numpy as np

FORMATS = ("E", "Q", "M", "A")
FORMAT_NAMES = {"E": "euler", "Q": "quat", "M": "rot6d", "A": "axes"}
FLIP = np.diag([1.0, -1.0, -1.0])  # half turn about the approach axis


# ---------------------------------------------------------------------- basic rotations


def rot_x(deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_z(deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def from_axes(approach, closing) -> np.ndarray:
    """Gram-Schmidt: approach is kept, closing is made perpendicular to it."""
    a = np.asarray(approach, dtype=np.float64)
    a = a / np.linalg.norm(a)
    c = np.asarray(closing, dtype=np.float64)
    c = c - a * float(a @ c)
    norm = np.linalg.norm(c)
    if norm < 1e-6:
        raise ValueError("closing is parallel to approach")
    c = c / norm
    return np.column_stack([a, c, np.cross(a, c)])


def euler_to_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    return rot_z(yaw) @ rot_y(pitch) @ rot_x(roll)


def matrix_to_euler(m) -> tuple[float, float, float]:
    """Same convention and gimbal-lock folding as xsteer.agents.e2e_harness.mat_to_rpy."""
    m = np.asarray(m, dtype=np.float64)
    pitch = math.asin(float(np.clip(-m[2, 0], -1.0, 1.0)))
    if abs(m[2, 0]) < 1 - 1e-9:
        roll = math.atan2(m[2, 1], m[2, 2])
        yaw = math.atan2(m[1, 0], m[0, 0])
    else:  # gimbal lock: yaw is folded into roll
        roll = math.atan2(-m[1, 2], m[1, 1])
        yaw = 0.0
    return math.degrees(roll), math.degrees(pitch), math.degrees(yaw)


def quat_to_matrix(w: float, x: float, y: float, z: float) -> np.ndarray:
    q = np.array([w, x, y, z], dtype=np.float64)
    norm = np.linalg.norm(q)
    if norm < 1e-9:
        raise ValueError("zero quaternion")
    w, x, y, z = q / norm
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def matrix_to_quat(m) -> tuple[float, float, float, float]:
    m = np.asarray(m, dtype=np.float64)
    trace = np.trace(m)
    if trace > 0:
        s = 2 * math.sqrt(trace + 1)
        q = [s / 4, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2 * math.sqrt(1 + m[0, 0] - m[1, 1] - m[2, 2])
        q = [(m[2, 1] - m[1, 2]) / s, s / 4, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = 2 * math.sqrt(1 + m[1, 1] - m[0, 0] - m[2, 2])
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, s / 4, (m[1, 2] + m[2, 1]) / s]
    else:
        s = 2 * math.sqrt(1 + m[2, 2] - m[0, 0] - m[1, 1])
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, s / 4]
    q = np.asarray(q) / np.linalg.norm(q)
    if q[0] < 0:
        q = -q
    return tuple(float(v) for v in q)


# ---------------------------------------------------------------------- formats


def render(m, fmt: str) -> dict[str, Any]:
    """The orientation as the fields a model sees, rounded like the harness reports."""
    m = np.asarray(m, dtype=np.float64)
    if fmt == "E":
        roll, pitch, yaw = matrix_to_euler(m)
        return {"roll": _r(roll, 1), "pitch": _r(pitch, 1), "yaw": _r(yaw, 1)}
    if fmt == "Q":
        return dict(
            zip(("qw", "qx", "qy", "qz"), (_r(v, 4) for v in matrix_to_quat(m)), strict=True)
        )
    if fmt == "M":
        keys = ("r00", "r10", "r20", "r01", "r11", "r21")
        values = [m[0, 0], m[1, 0], m[2, 0], m[0, 1], m[1, 1], m[2, 1]]
        return dict(zip(keys, (_r(v, 4) for v in values), strict=True))
    if fmt == "A":
        return {
            "approach": [_r(v, 4) for v in m[:, 0]],
            "closing": [_r(v, 4) for v in m[:, 1]],
        }
    raise ValueError(f"unknown format {fmt!r}")


def parse(fields: dict[str, Any], fmt: str) -> np.ndarray:
    """A model's fields -> rotation matrix; raises ValueError on missing or bad fields."""
    try:
        if fmt == "E":
            return euler_to_matrix(*(float(fields[k]) for k in ("roll", "pitch", "yaw")))
        if fmt == "Q":
            return quat_to_matrix(*(float(fields[k]) for k in ("qw", "qx", "qy", "qz")))
        if fmt == "M":
            v = [float(fields[k]) for k in ("r00", "r10", "r20", "r01", "r11", "r21")]
            return from_axes(v[:3], v[3:])
        if fmt == "A":
            a = [float(x) for x in fields["approach"]]
            c = [float(x) for x in fields["closing"]]
            if len(a) != 3 or len(c) != 3:
                raise ValueError("approach and closing need three numbers each")
            return from_axes(a, c)
    except (KeyError, TypeError) as err:
        raise ValueError(f"missing or bad field: {err}") from None
    raise ValueError(f"unknown format {fmt!r}")


def angle_error(predicted, truth, symmetric: bool = True) -> float:
    """Rotation angle (degrees) between two orientations."""

    def angle(a, b):
        relative = np.asarray(a).T @ np.asarray(b)
        return math.degrees(math.acos(float(np.clip((np.trace(relative) - 1) / 2, -1.0, 1.0))))

    error = angle(predicted, truth)
    return min(error, angle(np.asarray(predicted) @ FLIP, truth)) if symmetric else error


def extract_json(text: str) -> dict[str, Any]:
    """The last JSON object in a model's reply."""
    candidates = re.findall(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", text or "", flags=re.S)
    for candidate in reversed(candidates):
        try:
            value = json.loads(candidate)
        except ValueError:
            continue
        if isinstance(value, dict):
            return value
    raise ValueError("no JSON object in the reply")


def _r(value: float, digits: int) -> float:
    rounded = round(float(value), digits)
    return 0.0 if rounded == 0 else rounded  # no "-0.0"
