"""Compare frozen and replanned physical trials; create a labelled paired video."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text())


def differences(left, right, path=""):
    if isinstance(left, dict) and isinstance(right, dict):
        result = []
        for key in sorted(left.keys() | right.keys()):
            child = path + "/" + key
            if key not in left or key not in right:
                result.append(child)
            else:
                result.extend(differences(left[key], right[key], child))
        return result
    return [] if left == right else [path]


def only_obstacle_and_task_identity_differ(native, motion):
    """Allow the new loader's task ID, while comparing every physical setting."""
    changed = set(differences(native, motion))
    # Historical snapshots represented the added static prim as an object pose.
    if changed == {"/object_pose/xsteer_deposit_coin_obstacle"}:
        return True
    allowed = {"/added_obstacle"}
    if native.get("native_task_name") == "deposit_coin" and motion.get("native_task_name") == (
        "deposit_coin_motion"
    ):
        allowed.add("/native_task_name")
        before = native.get("configs", {}).get("eval_cfg", {}).get("task_name")
        after = motion.get("configs", {}).get("eval_cfg", {}).get("task_name")
        if (before, after) == ("deposit_coin", "deposit_coin_motion"):
            allowed.add("/configs/eval_cfg/task_name")
    return bool(
        "/added_obstacle" in changed
        and changed <= allowed
        and motion.get("added_obstacle", {}).get("static_collider") is True
    )


def transport_path(trajectory, start):
    release = np.flatnonzero(trajectory["phase"] == "release")
    stop = int(release[0]) if len(release) else len(trajectory["coin_pose"])
    return trajectory["coin_pose"][start:stop, :3]


def verified_handover_pair(baseline, replanned, donor_arm=None):
    """Require a measured transfer with the same requested roles in both trials."""
    donor = donor_arm or baseline.get("donor_arm")
    if donor not in ("left", "right"):
        return False
    receiver = "left" if donor == "right" else "right"
    return all(
        result.get("handover_verified") is True
        and result.get("donor_arm") == donor
        and result.get("receiver_arm") == receiver
        for result in (baseline, replanned)
    )


def path_comparison(reference, replanned):
    if not len(reference) or not len(replanned):
        return None
    distances = np.linalg.norm(reference[:, None, :] - replanned[None, :, :], axis=-1)
    lengths = [
        float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()) for p in (reference, replanned)
    ]
    return {
        "reference_length_m": lengths[0],
        "replanned_length_m": lengths[1],
        "length_increase_fraction": lengths[1] / lengths[0] - 1 if lengths[0] else None,
        "symmetric_nearest_path_max_distance_m": float(
            max(distances.min(axis=0).max(), distances.min(axis=1).max())
        ),
        "metric_scope": (
            "Actual coin positions during transport, before release; geometry, not time alignment."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--baseline-replay", type=Path, required=True)
    parser.add_argument("--native-settings", type=Path, required=True)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--replanned", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--require-bimanual", action="store_true")
    parser.add_argument("--donor-arm", choices=["left", "right"])
    parser.add_argument("--include-native", action="store_true")
    parser.add_argument("--analysis-only", action="store_true", help="Write metrics without ffmpeg")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new comparison output directory")
    args.output.mkdir(parents=True)
    reference_actions = np.load(args.reference / "actions.npy")
    frozen_actions = np.load(args.frozen / "actions.npy")
    planned_actions = np.load(args.replanned / "actions.npy")
    reference = np.load(args.reference / "trajectory.npz")
    frozen = np.load(args.frozen / "trajectory.npz")
    replanned = np.load(args.replanned / "trajectory.npz")
    frozen_result = read(args.frozen / "result.json")
    planned_result = read(args.replanned / "result.json")
    entry = read(args.frozen / "entry.json")
    same_entry = entry == read(args.replanned / "entry.json")
    native_settings = read(args.native_settings)
    motion_settings = read(args.replanned / "native_settings.json")
    settings_diff = differences(native_settings, motion_settings)
    settings_only_obstacle = only_obstacle_and_task_identity_differ(
        native_settings, motion_settings
    )
    initial_a = np.load(args.baseline_replay / "initial_poses.npz")
    initial_b = np.load(args.frozen / "initial_poses.npz")
    same_initial = all(np.array_equal(initial_a[k], initial_b[k]) for k in initial_a.files)
    prefix = next(
        i
        for i, phase in enumerate(reference["phase"])
        if phase in ("carry_to_midpoint", "handover_upright_transport")
    )
    same_prefix = np.array_equal(reference_actions[:prefix], planned_actions[:prefix])
    n = min(len(frozen_actions), len(reference_actions))
    deviations = np.linalg.norm(
        reference["coin_pose"][:n, :3] - frozen["coin_pose"][:n, :3], axis=1
    )
    deviated = np.flatnonzero(deviations > 0.001)
    same_actions = np.array_equal(reference_actions, frozen_actions)
    baseline_result = read(args.baseline_replay / "result.json")
    baseline_success = baseline_result["physical_task_success"]
    bimanual_verified = verified_handover_pair(baseline_result, planned_result, args.donor_arm)
    frozen_success = frozen_result["physical_task_success"]
    replanned_success = planned_result["physical_task_success"]
    dims = [entry["task_kwargs"]["obstacle_" + k] for k in ("length", "width", "height")]
    result = {
        "dimensions_m": dims,
        "reference_actions_sha256": hashlib.sha256(
            (args.reference / "actions.npy").read_bytes()
        ).hexdigest(),
        "reference_no_obstacle_success": baseline_success,
        "frozen_success": frozen_success,
        "replanned_success": replanned_success,
        "frozen_actions": len(frozen_actions),
        "replanned_actions": len(planned_actions),
        "frozen_actions_identical_to_reference": same_actions,
        "frozen_and_replanned_entry_identical": same_entry,
        "frozen_initial_native_objects_identical": same_initial,
        "settings_differences": settings_diff,
        "settings_only_added_obstacle": settings_only_obstacle,
        "unchanged_prefix_action_count": prefix,
        "grasp_and_lift_prefix_identical": same_prefix,
        "grasp_and_lift_coin_states_identical": bool(
            np.array_equal(reference["coin_pose"][:prefix], replanned["coin_pose"][:prefix])
        ),
        "first_frozen_coin_deviation_gt_1mm_action": int(deviated[0] + 1)
        if len(deviated)
        else None,
        "max_frozen_coin_position_deviation_m": float(deviations.max()),
        "replanned_native_rubric": planned_result["native_result"],
        "bimanual_required": args.require_bimanual,
        "requested_donor_arm": args.donor_arm,
        "layout_provenance": planned_result.get("layout_provenance"),
        "baseline_and_replanned_handover_verified": bimanual_verified,
        "transport_geometry": path_comparison(
            transport_path(reference, prefix), transport_path(replanned, prefix)
        ),
        "qualifies_for_requested_contrast": bool(
            baseline_success
            and not frozen_success
            and replanned_success
            and same_actions
            and same_entry
            and same_initial
            and settings_only_obstacle
            and same_prefix
            and (not args.require_bimanual or bimanual_verified)
        ),
        "scope": (
            "One pinned official layout; privileged waypoint+IK feasibility, not a VLA success rate"
        ),
    }
    (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    if args.analysis_only:
        print(json.dumps(result, indent=2))
        return
    dimensions = " x ".join(f"{v * 100:g}" for v in dims) + " cm"
    labels = [
        f"{dimensions} | Frozen: {'SUCCESS' if frozen_success else 'FAIL'}",
        f"Replanned: {'SUCCESS' if replanned_success else 'FAIL'} "
        f"({len(planned_actions)}/300 actions)",
    ]
    clips = [args.frozen, args.replanned]
    if args.include_native:
        clips.insert(0, args.baseline_replay)
        labels.insert(0, f"Native, no obstacle: {'SUCCESS' if baseline_success else 'FAIL'}")
    filters = []
    duration = max(len(frozen_actions), len(planned_actions)) / 25
    for i, label in enumerate(labels):
        text_path = args.output / f"label_{i}.txt"
        text_path.write_text(label)
        filters.append(
            f"[{i}:v]tpad=stop_mode=clone:stop_duration=20,trim=duration={duration},"
            f"setpts=PTS-STARTPTS,pad=iw:ih+44:0:44:black,"
            f"drawtext=textfile={text_path}:fontcolor=white:fontsize=18:x=12:y=12[v{i}]"
        )
    filters.append(
        "".join(f"[v{i}]" for i in range(len(clips))) + f"hstack=inputs={len(clips)}[out]"
    )
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error"]
    for p in clips:
        command += ["-i", str(p / "head.mp4")]
    command += [
        "-filter_complex",
        ";".join(filters),
        "-map",
        "[out]",
        "-r",
        "25",
        "-c:v",
        "libx264",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        str(args.output / "comparison.mp4"),
    ]
    subprocess.run(command, check=True)
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            "5.6",
            "-i",
            str(args.output / "comparison.mp4"),
            "-frames:v",
            "1",
            str(args.output / "comparison.png"),
        ],
        check=True,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
