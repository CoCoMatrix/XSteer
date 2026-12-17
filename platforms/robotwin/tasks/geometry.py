"""Collision geometry used by RoboTwin oracles and instance binding."""

from itertools import product

import numpy as np
import sapien


def vertices(actor):
    """Collision vertices in actor frame, including each shape's local transform."""
    rows = []
    for body in actor.actor.components:
        if not isinstance(body, sapien.physx.PhysxRigidBaseComponent):
            continue
        for shape in body.collision_shapes:
            if isinstance(shape, sapien.physx.PhysxCollisionShapeBox):
                pts = np.array(list(product((-1, 1), repeat=3))) * shape.half_size
            elif isinstance(shape, sapien.physx.PhysxCollisionShapeSphere):
                # Conservative local envelope for support/reset diagnostics.
                pts = np.array(list(product((-1, 1), repeat=3))) * shape.radius
            else:
                pts = np.asarray(shape.vertices) * np.asarray(shape.scale)
            t = shape.local_pose.to_transformation_matrix()
            rows.append(pts @ t[:3, :3].T + t[:3, 3])
    return np.concatenate(rows)


def local_vertices(actor):
    local = actor.config.get("paired_collision_vertices")
    if local is None:
        local = vertices(actor)
        actor.config["paired_collision_vertices"] = local
    return local


def world_vertices(actor):
    local = local_vertices(actor)
    t = actor.actor.get_pose().to_transformation_matrix()
    return local @ t[:3, :3].T + t[:3, 3]


def bounds(actor):
    points = world_vertices(actor)
    return points.min(axis=0), points.max(axis=0)


def upright(actor, axis=1, *, max_degrees):
    rotation = actor.get_pose().to_transformation_matrix()
    return rotation[2, axis] > np.cos(np.deg2rad(max_degrees))
