"""Shared CPU geometry checks; no task-specific scene parameters."""

import numpy as np


def overlaps_aabb(lo, hi, other_lo, other_hi, *, tolerance=1e-6):
    """Strict volume overlap (touching a support surface is allowed)."""
    return bool(np.all(np.minimum(hi, other_hi) - np.maximum(lo, other_lo) > tolerance))


def transform_points(points, record):
    """Native saved-layout wxyz pose, applied to asset-local vertices."""
    from pxr import Gf

    w, x, y, z = record["default_ori"]
    rotation = Gf.Matrix3d(Gf.Quatd(w, Gf.Vec3d(x, y, z)).GetNormalized())
    return (np.asarray(points) * record.get("scale", [1, 1, 1])) @ np.array(rotation) + np.array(
        record["default_pos"]
    )


def segment_intersects_box(start, end, lo, hi):
    """Closed segment / AABB test, including zero-length and axis-parallel segments."""
    start, end, lo, hi = (np.asarray(x, dtype=float) for x in (start, end, lo, hi))
    if any(x.shape != (3,) or not np.isfinite(x).all() for x in (start, end, lo, hi)):
        raise ValueError("Expected four finite 3D vectors")
    t0, t1 = 0.0, 1.0
    for p, d, a, b in zip(start, end - start, lo, hi, strict=True):
        if abs(d) < 1e-12:
            if p < a or p > b:
                return False
        else:
            near, far = sorted(((a - p) / d, (b - p) / d))
            t0, t1 = max(t0, near), min(t1, far)
            if t0 > t1:
                return False
    return True
