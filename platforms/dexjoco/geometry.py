"""Visible-geometry bounds and native camera conversion utilities."""

import numpy as np


def descendants(model, root):
    result = {root}
    for body in range(root + 1, model.nbody):
        if int(model.body_parentid[body]) in result:
            result.add(body)
    return result


def visual_bounds(model, positions, matrices, root):
    import mujoco

    bodies = descendants(model, root)
    bounds = []
    for geom in range(model.ngeom):
        if model.geom_bodyid[geom] not in bodies or model.geom_rgba[geom, 3] <= 0:
            continue
        if model.geom_group[geom] > 2:
            continue
        rotation = matrices[geom].reshape(3, 3)
        position, size, kind = positions[geom], model.geom_size[geom], model.geom_type[geom]
        if kind == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = model.geom_dataid[geom]
            start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
            vertices = model.mesh_vert[start : start + count] @ rotation.T + position
            bounds.extend([vertices.min(axis=0), vertices.max(axis=0)])
            continue
        if kind == mujoco.mjtGeom.mjGEOM_BOX:
            extent = np.abs(rotation) @ size
        elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
            extent = np.full(3, size[0])
        elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
            extent = size[0] * np.linalg.norm(rotation[:, :2], axis=1) + size[1] * np.abs(
                rotation[:, 2]
            )
        elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
            extent = size[0] + size[1] * np.abs(rotation[:, 2])
        elif kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
            extent = np.linalg.norm(rotation * size, axis=1)
        else:
            raise ValueError(f"Unsupported target visual geometry: {kind}")
        bounds.extend([position - extent, position + extent])
    if not bounds:
        raise ValueError("Object has no visible geometry")
    return np.min(bounds, axis=0), np.max(bounds, axis=0)


def visual_center(model, positions, matrices, root):
    low, high = visual_bounds(model, positions, matrices, root)
    return (low + high) / 2
