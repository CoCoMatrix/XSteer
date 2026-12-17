"""Compose real object USDs and audit a saved layout, without claiming robot feasibility.

Requires numpy and usd-core, not Isaac. --objects-root points at Assets/Object/RoboDojo.
The exported USD is an object-only geometry preview, not a simulated camera capture.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from platforms.robodojo.tasks.deposit_coin_motion import (
    ObstacleSpec,
    author_obstacle,
    overlaps_aabb,
    segment_intersects_box,
    transform_points,
)


def audit(layout_path, objects_root, output, spec):
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    layout = json.loads(layout_path.read_text())
    table = layout["Table"]
    table_height = table["default_pos"][2] + table["scale"][2] / 2
    spec.check_table(
        {
            "height": table_height,
            "pos": table["default_pos"],
            "size": [
                -table["scale"][0] / 2,
                -table["scale"][1] / 2,
                table["scale"][0] / 2,
                table["scale"][1] / 2,
            ],
        }
    )
    output.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(output / "objects_only.usda"))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = "/World/envs/env_0"
    UsdGeom.Xform.Define(stage, root)
    table_cube = UsdGeom.Cube.Define(stage, root + "/table")
    table_cube.CreateSizeAttr(1.0)
    table_cube.AddTranslateOp().Set(Gf.Vec3d(*table["default_pos"]))
    table_cube.AddScaleOp().Set(Gf.Vec3d(*table["scale"]))
    table_cube.CreateDisplayColorAttr([Gf.Vec3f(0.45, 0.33, 0.2)])
    obstacle = author_obstacle(stage, root, spec, table_height)
    lo, hi = spec.bounds(table_height)
    boxes, records, metadata, hashes = {}, {}, {}, {}
    for kind in ("Rigid", "Geometry"):
        for category, items in layout[kind].items():
            for record in items:
                label = record["label"]
                if label not in ("coin0", "vertical_coin_stand", "piggy_bank"):
                    continue
                directory = objects_root / kind / category / f"{record['category_idx']:05d}"
                meta_path, asset = directory / "metadata.json", directory / "object.usdz"
                metadata[label] = json.loads(meta_path.read_text())
                records[label] = record
                for file in (meta_path, asset):
                    hashes[str(file.relative_to(objects_root))] = hashlib.sha256(
                        file.read_bytes()
                    ).hexdigest()
                wrapper = UsdGeom.Xform.Define(stage, root + "/" + label)
                wrapper.GetPrim().GetReferences().AddReference(str(asset.resolve()))
                wrapper.ClearXformOpOrder()
                wrapper.AddTranslateOp().Set(Gf.Vec3d(*record["default_pos"]))
                w, x, y, z = record["default_ori"]
                wrapper.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(
                    Gf.Quatd(w, Gf.Vec3d(x, y, z))
                )
                wrapper.AddScaleOp().Set(Gf.Vec3d(*record.get("scale", [1, 1, 1])))
                cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
                bounds = cache.ComputeWorldBound(wrapper.GetPrim()).ComputeAlignedRange()
                boxes[label] = [list(bounds.GetMin()), list(bounds.GetMax())]
                if bounds.IsEmpty() or not np.isfinite(boxes[label]).all():
                    raise ValueError(f"No valid USD bounds for {asset}")
    if set(boxes) != {"coin0", "vertical_coin_stand", "piggy_bank"}:
        raise ValueError("Expected exactly the three deposit_coin objects")
    overlap = {label: overlaps_aabb(lo, hi, *box) for label, box in boxes.items()}
    start = np.array(records["coin0"]["default_pos"])
    slot_local = metadata["piggy_bank"]["passive"]["functional"]["slot_opening"]["frame"][0][:3]
    slot = transform_points([slot_local], records["piggy_bank"])[0]
    approach = slot + [0, 0, 0.05]
    # This clearance is only a coin-centre geometric probe, NOT an arm/gripper model.
    clearance = 0.03
    travel_z = max(hi[2] + clearance * 2, approach[2] + clearance)
    path = np.array([start, [*start[:2], travel_z], [*slot[:2], travel_z], approach])
    path_clear = all(
        not segment_intersects_box(a, b, lo - clearance, hi + clearance)
        for a, b in zip(path[:-1], path[1:], strict=True)
    )
    result = {
        "validation_level": "usd_geometry_only",
        "layout_sha256": hashlib.sha256(layout_path.read_bytes()).hexdigest(),
        "asset_sha256": hashes,
        "dimensions_m": spec.dimensions.tolist(),
        "obstacle_bounds": [lo.tolist(), hi.tolist()],
        "obstacle_static_collider": bool(
            obstacle.HasAPI(UsdPhysics.CollisionAPI)
            and not obstacle.HasAPI(UsdPhysics.RigidBodyAPI)
        ),
        "object_usd_bounds": boxes,
        "initial_object_overlap": overlap,
        "straight_coin_to_preinsert_intersects_obstacle": segment_intersects_box(
            start, approach, lo, hi
        ),
        "coin_centre_over_obstacle_candidate": path.tolist(),
        "coin_centre_candidate_clear_of_obstacle": path_clear,
        "clearance_m": clearance,
        "geometry_valid": not any(overlap.values()) and path_clear,
        "robot_ik_validated": False,
        "physics_rollout_validated": False,
        "native_task_success": None,
        "limitations": "No robot, gripper, contacts, physics, RTX render or policy execution.",
    }
    stage.GetRootLayer().Save()
    (output / "geometry.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", type=Path, required=True)
    parser.add_argument("--objects-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--length", type=float, default=ObstacleSpec.length)
    parser.add_argument("--width", type=float, default=ObstacleSpec.width)
    parser.add_argument("--height", type=float, default=ObstacleSpec.height)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output directory; evidence is never overwritten")
    result = audit(
        args.layout,
        args.objects_root,
        args.output,
        ObstacleSpec(args.length, args.width, args.height),
    )
    print(json.dumps(result, indent=2))
    return 0 if result["geometry_valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
