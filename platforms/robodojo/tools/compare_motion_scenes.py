"""Compare native and Motion reset evidence, allowing only the declared scene edits."""

import argparse
import json
from copy import deepcopy
from pathlib import Path

import numpy as np

HEIGHT_LABELS = {
    "hang_mugs": ("mug0", "mug1", "mug2"),
    "put_bottles_into_dustbin": tuple(f"bottle{i}" for i in range(4)),
    "sort_nesting_dolls_by_size": tuple(f"doll{i}" for i in range(5)),
}


def tree_differences(a, b, path=""):
    if isinstance(a, dict) and isinstance(b, dict):
        result = []
        for key in sorted(a.keys() | b.keys()):
            p = f"{path}/{key}"
            result.extend(
                [p] if key not in a or key not in b else tree_differences(a[key], b[key], p)
            )
        return result
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [path]
        return [
            p
            for i, (x, y) in enumerate(zip(a, b, strict=True))
            for p in tree_differences(x, y, f"{path}/{i}")
        ]
    if isinstance(a, (float, int)) and isinstance(b, (float, int)):
        return [] if np.isclose(a, b, atol=1e-10, rtol=0) else [path]
    return [] if a == b else [path]


def remove_declared_height(tree, labels, height):
    if isinstance(tree, dict):
        if tree.get("label") in labels and "default_pos" in tree:
            tree["default_pos"][2] -= height
        for value in tree.values():
            remove_declared_height(value, labels, height)
    elif isinstance(tree, list):
        for value in tree:
            remove_declared_height(value, labels, height)


def compare(native, motion, entry, additions, *, paired_reference=False):
    base, task = entry["base_task"], entry["task"]
    height = entry["task_kwargs"].get("pedestal_height", 0.0)
    labels = HEIGHT_LABELS.get(base, ())
    n, m = deepcopy(native), deepcopy(motion)
    reference_task = task if paired_reference else base
    identity_ok = (
        n["native_task_name"] == reference_task
        and m["native_task_name"] == task == base + "_motion"
    )
    m["native_task_name"] = n["native_task_name"]
    n_eval, m_eval = n["configs"]["eval_cfg"], m["configs"]["eval_cfg"]
    identity_ok &= n_eval["task_name"] == reference_task and m_eval["task_name"] == task
    m_eval["task_name"] = n_eval["task_name"]
    remove_declared_height(m, labels, height)
    object_report = {}
    n_objects, m_objects = n.pop("object_pose"), m.pop("object_pose")
    for label in sorted(n_objects.keys() | m_objects.keys()):
        if label not in n_objects or label not in m_objects:
            object_report[label] = {"passed": False, "missing": True}
            continue
        a, b = np.asarray(n_objects[label], float), np.asarray(m_objects[label], float)
        expected = a[:3].copy()
        if label in labels:
            expected[2] += height
        delta = np.linalg.norm(expected - b[:3])
        qa, qb = a[3:] / np.linalg.norm(a[3:]), b[3:] / np.linalg.norm(b[3:])
        angle = np.rad2deg(2 * np.arccos(np.clip(abs(qa @ qb), 0, 1)))
        object_report[label] = {
            "passed": bool(delta <= 0.001 and angle <= 1.0),
            "position_error_m": float(delta),
            "rotation_error_deg": float(angle),
        }
    # Measured robot/camera values may differ at floating-point precision after settling.
    measured = {}
    for field in ("ee_pose", "joint_positions_and_grippers", "cameras"):
        a, b = n.pop(field), m.pop(field)
        differences = tree_differences(a, b)
        measured[field] = differences
    changed = tree_differences(n, m)
    expected_count = len(labels) if height else 1
    additions_ok = len(additions) == expected_count and all(
        b["role"] == ("pedestal" if height else "obstacle") for b in additions
    )
    colliders_ok = bool(additions) and all(b.get("static_collider") is True for b in additions)
    return {
        "passed": bool(
            identity_ok
            and additions_ok
            and colliders_ok
            and not changed
            and not any(measured.values())
            and all(row["passed"] for row in object_report.values())
        ),
        "task_identity_ok": bool(identity_ok),
        "reference_kind": "inherited_official_scene_no_obstacle" if paired_reference else "native",
        "added_geometry_count_ok": additions_ok,
        "static_colliders_ok": colliders_ok,
        "unexpected_config_differences": changed,
        "measured_robot_camera_differences": measured,
        "objects": object_report,
        "pose_tolerance": {"position_m": 0.001, "rotation_deg": 1.0},
        "scope": "Reset scene/settings only, not motion success or OOD certification.",
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", required=True, type=Path)
    p.add_argument("--motion", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    if args.output.exists():
        p.error("Use a fresh evidence file")

    def read(path):
        return json.loads(path.read_text())

    reference = read(args.base / "result.json")
    paired = reference.get("reference_kind") == "inherited_official_scene_no_obstacle"
    entry = read(args.motion / "entry.json")
    if paired:
        before = read(args.base / "entry.json")
        kwargs = dict(before["task_kwargs"])
        if kwargs.pop("obstacle_enabled", None) is not False or kwargs != entry["task_kwargs"]:
            raise ValueError("Paired reference must differ only by obstacle_enabled=False")
        if before["task"] != entry["task"] or reference.get("layout_provenance") != read(
            args.motion / "result.json"
        ).get("layout_provenance"):
            raise ValueError("Paired reference task/layout provenance mismatch")
    result = compare(
        read(args.base / "native_settings.json"),
        read(args.motion / "native_settings.json"),
        entry,
        read(args.motion / "added_geometry.json"),
        paired_reference=paired,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
