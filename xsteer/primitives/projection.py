"""Pinhole projection in the repository's camera convention (OpenCV, see conventions.py)."""

from __future__ import annotations

import numpy as np

# OpenGL camera axes (x right, y up, z backward) -> OpenCV (x right, y down, z forward).
_GL_TO_CV = np.diag([1.0, -1.0, -1.0, 1.0])


def opengl_to_opencv(T_world_cam_gl: np.ndarray) -> np.ndarray:
    """Convert a camera-to-world pose from OpenGL axes to OpenCV axes."""
    return np.asarray(T_world_cam_gl, dtype=float) @ _GL_TO_CV


def project_points(
    points_world: np.ndarray, K: np.ndarray, T_world_cam: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Project (N, 3) world points. Returns pixel coords (N, 2) and camera-frame depth (N,).

    Points with depth <= 0 are behind the camera; callers must drop them.
    """
    pts = np.atleast_2d(np.asarray(points_world, dtype=float))
    T_cam_world = np.linalg.inv(np.asarray(T_world_cam, dtype=float))
    cam = pts @ T_cam_world[:3, :3].T + T_cam_world[:3, 3]
    depth = cam[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        uvw = cam @ np.asarray(K, dtype=float).T
        uv = uvw[:, :2] / uvw[:, 2:3]
    return uv, depth
