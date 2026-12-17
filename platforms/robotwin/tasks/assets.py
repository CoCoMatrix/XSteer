"""Original, recognisable rigid compound meshes, in metres, local +Z up.

Each visual component has its own convex collision hull (including limbs/rim).
These are stylised assets, not renamed upstream boxes. No external asset download.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

from .catalog import ASSET_VERSION

# Physical dimensions approximate the mother object's graspable envelope.
MASS_KG = {
    "flashlight": 0.01,
    "lobster": 0.01,
    "crab": 0.001,
    "padlock": 0.01,
    "pepper_mill": 0.01,
    "seashell": 0.01,
}


def meshes(category):
    import trimesh as tm

    parts = []

    def ellipsoid(p, r, color):
        m = tm.creation.icosphere(subdivisions=2)
        m.apply_scale(r)
        m.apply_translation(p)
        parts.append((m, color))

    def box(p, size, color):
        m = tm.creation.box(extents=size)
        m.apply_translation(p)
        parts.append((m, color))

    def cylinder(p, radius, height, color):
        m = tm.creation.cylinder(radius=radius, height=height, sections=24)
        m.apply_translation(p)
        parts.append((m, color))

    def rod(a, b, r, color):
        a, b = np.array(a), np.array(b)
        m = tm.creation.cylinder(radius=r, height=np.linalg.norm(b - a), sections=12)
        m.apply_transform(tm.geometry.align_vectors([0, 0, 1], b - a))
        m.apply_translation((a + b) / 2)
        parts.append((m, color))

    red, black, brass, cream = (
        [0.72, 0.12, 0.055],
        [0.065, 0.075, 0.09],
        [0.72, 0.49, 0.12],
        [0.88, 0.73, 0.53],
    )
    if category == "padlock":
        box([0, -0.012, 0.011], [0.044, 0.042, 0.022], brass)
        # Closed shackle lies flat in XY. Open centre is real geometry.
        rod([-0.016, 0.006, 0.011], [-0.016, 0.025, 0.011], 0.004, [0.58, 0.61, 0.64])
        rod([0.016, 0.006, 0.011], [0.016, 0.025, 0.011], 0.004, [0.58, 0.61, 0.64])
        for a, b in zip(
            np.linspace(0, np.pi, 13)[:-1], np.linspace(0, np.pi, 13)[1:], strict=False
        ):
            rod(
                [0.016 * np.cos(a), 0.025 + 0.016 * np.sin(a), 0.011],
                [0.016 * np.cos(b), 0.025 + 0.016 * np.sin(b), 0.011],
                0.004,
                [0.58, 0.61, 0.64],
            )
        cylinder([0, -0.014, 0.0225], 0.004, 0.001, black)
        box([0, -0.020, 0.0225], [0.003, 0.008, 0.001], black)
    elif category == "flashlight":
        cylinder([0, 0, 0.09], 0.024, 0.18, black)
        cylinder([0, 0, 0.182], 0.030, 0.036, [0.22, 0.24, 0.27])
        cylinder([0, 0, 0.201], 0.026, 0.002, [0.88, 0.91, 0.87])
        for z in [0.015, 0.025, 0.145, 0.155]:
            cylinder([0, 0, z], 0.0255, 0.003, [0.32, 0.34, 0.37])
        ellipsoid([0, -0.024, 0.125], [0.008, 0.003, 0.012], [0.9, 0.42, 0.08])
    elif category == "pepper_mill":
        # Turned-wood profile, broad base, waist and round knob.
        for z, r, h in [
            (0.008, 0.027, 0.016),
            (0.025, 0.024, 0.018),
            (0.046, 0.019, 0.026),
            (0.067, 0.021, 0.016),
            (0.081, 0.027, 0.012),
        ]:
            cylinder([0, 0, z], r, h, [0.33, 0.15, 0.055])
        ellipsoid([0, 0, 0.095], [0.027, 0.027, 0.025], [0.42, 0.23, 0.09])
        cylinder([0, 0, 0.122], 0.005, 0.005, [0.65, 0.66, 0.66])
    elif category in ("lobster", "crab"):
        lobster = category == "lobster"
        if not lobster:
            # Chamfered carapace: flat side bands for grasping, tapered crown.
            outline = np.array(
                [
                    [-0.0185, -0.020],
                    [0.0185, -0.020],
                    [0.0225, -0.016],
                    [0.0225, 0.016],
                    [0.0185, 0.020],
                    [-0.0185, 0.020],
                    [-0.0225, 0.016],
                    [-0.0225, -0.016],
                ]
            )
            vertices = np.concatenate(
                [
                    np.c_[outline * scale, np.full(8, z)]
                    for z, scale in [(0, 0.75), (0.008, 1), (0.022, 1), (0.032, 0.7), (0.036, 0.2)]
                ]
            )
            parts.append((tm.points.PointCloud(vertices).convex_hull, red))
        ellipsoid(
            [0, 0, 0.018], [0.025 if lobster else 0.026, 0.033 if lobster else 0.021, 0.018], red
        )
        for side in [-1, 1]:
            for y in [-0.016, -0.005, 0.008]:
                rod([side * 0.016, y, 0.014], [side * 0.032, y - 0.009, 0.007], 0.003, red)
                rod([side * 0.032, y - 0.009, 0.007], [side * 0.039, y - 0.019, 0.004], 0.0025, red)
            rod([side * 0.016, 0.018, 0.019], [side * 0.032, 0.035, 0.014], 0.004, red)
            ellipsoid([side * 0.035, 0.043, 0.015], [0.009, 0.015, 0.008], red)
            rod([side * 0.039, 0.052, 0.015], [side * 0.045, 0.059, 0.015], 0.003, red)
            ellipsoid([side * 0.010, 0.027, 0.030], [0.003] * 3, black)
        if lobster:
            for y, r in [(-0.034, 0.016), (-0.044, 0.014), (-0.053, 0.012)]:
                ellipsoid([0, y, 0.011], [r, 0.010, 0.010], red)
            for x in [-0.010, 0, 0.010]:
                ellipsoid([x, -0.063, 0.006], [0.010, 0.012, 0.005], red)
            for side in [-1, 1]:
                rod([side * 0.008, 0.025, 0.027], [side * 0.018, 0.070, 0.028], 0.001, red)
    elif category == "seashell":
        # Thick ribbed scallop shell, flattened underside and graspable crown.
        ellipsoid([0, 0, 0.012], [0.029, 0.032, 0.012], cream)
        for a in np.linspace(-1.2, 1.2, 11):
            rod(
                [0, -0.023, 0.012],
                [0.029 * np.sin(a), 0.026 * np.cos(a), 0.016],
                0.002,
                [0.67, 0.42, 0.29],
            )
        ellipsoid([0, -0.026, 0.009], [0.014, 0.012, 0.009], cream)
    else:
        raise ValueError(category)
    if category in ("lobster", "crab"):
        scale = [0.8, 0.5, 1] if category == "lobster" else [0.75, 0.75, 1]
        for mesh, _color in parts:
            mesh.apply_scale(scale)
    return parts


def prepare(category, cache):
    """Export deterministic visual/convex parts; return paths and bounds."""
    parts = meshes(category)
    contents = [mesh.export(file_type="obj") for mesh, color in parts]
    digest = hashlib.sha256(
        ("".join(contents) + json.dumps([c for m, c in parts]) + str(MASS_KG[category])).encode()
    ).hexdigest()
    directory = Path(cache) / ASSET_VERSION / category / digest
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, ((_mesh, color), content) in enumerate(zip(parts, contents, strict=True)):
        path = directory / f"part-{i:02}.obj"
        if not path.exists():
            import os
            import tempfile

            with tempfile.NamedTemporaryFile(mode="w", dir=directory, delete=False) as tmp:
                tmp.write(content)
            os.replace(tmp.name, path)
        paths.append((path, color))
    vertices = np.concatenate([m.vertices for m, _ in parts])
    import trimesh as tm

    hull = tm.points.PointCloud(vertices).convex_hull
    metadata = dict(
        support_vertices_m=hull.vertices.tolist(),
        category=category,
        version=ASSET_VERSION,
        sha256=digest,
        bounds_m=[vertices.min(0).tolist(), vertices.max(0).tolist()],
        mass_kg=MASS_KG[category],
        collision="per-component convex hull",
        provenance="original procedural meshes; tasks/assets.py",
        local_up=[0, 0, 1],
    )
    (directory / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return paths, metadata


def create(env, category, pose, cache):
    import sapien
    from envs.utils.actor_utils import Actor

    paths, metadata = prepare(category, cache)
    builder = env.scene.create_actor_builder()
    material = sapien.physx.PhysxMaterial(0.8, 0.8, 0)
    for path, color in paths:
        builder.add_convex_collision_from_file(str(path), material=material)
        builder.add_visual_from_file(
            str(path), material=sapien.render.RenderMaterial(base_color=[*color, 1])
        )
    builder.set_initial_pose(pose)
    entity = builder.build(name=category)
    low, high = np.array(metadata["bounds_m"])
    # Same contact-frame convention as RoboTwin create_box; +Y approaches downward.
    rotations = [
        [[0, 0, 1], [1, 0, 0], [0, 1, 0]],
        [[1, 0, 0], [0, 0, -1], [0, 1, 0]],
        [[-1, 0, 0], [0, 0, 1], [0, 1, 0]],
        [[0, 0, -1], [-1, 0, 0], [0, 1, 0]],
    ]
    contacts = []
    if category == "flashlight":
        rotations = [
            [[0, 0, 1], [0, -1, 0], [1, 0, 0]],
            [[0, -1, 0], [0, 0, -1], [1, 0, 0]],
            [[0, 1, 0], [0, 0, 1], [1, 0, 0]],
            [[0, 0, -1], [0, 1, 0], [1, 0, 0]],
        ]
        heights = [0.17, 0.045]
    else:
        heights = [(low[2] + high[2]) / 2]
    for z in heights:
        for rotation in rotations:
            mat = np.eye(4)
            mat[:3, :3] = rotation
            mat[:3, 3] = [0, 0, z]
            contacts.append(mat.tolist())
    fp = np.diag([1.0, -1.0, -1.0, 1.0])
    config = dict(
        scale=[1, 1, 1],
        center=((low + high) / 2).tolist(),
        extents=(high - low).tolist(),
        contact_points_pose=contacts,
        functional_matrix=[fp.tolist()],
        target_pose=[np.eye(4).tolist()],
        transform_matrix=np.eye(4).tolist(),
        contact_points_group=[list(range(len(contacts)))],
        contact_points_mask=[True],
        semantic_asset=metadata,
    )
    return Actor(entity, config, mass=MASS_KG[category])
