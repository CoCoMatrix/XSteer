"""Inspect replacement mugs and physical hanging fixtures, not robot rollouts."""

import argparse
import faulthandler
import json
import subprocess
import traceback
from pathlib import Path

import numpy as np
from PIL import Image

from platforms.robodojo.adapter import RoboDojoAdapter, as_numpy
from platforms.robodojo.variants.instruct.semantic import build_hang_mugs


def plain(value):
    if hasattr(value, "detach"):
        return as_numpy(value).tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--order", choices=("a", "b"), default="a")
    parser.add_argument("--negatives", action="store_true")
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    report = {"passed": False, "seed": args.seed, "scope": "physical state fixture", "stages": []}
    adapter = RoboDojoAdapter()
    encoder = None
    recording = False
    video_frames = 0
    report["cases"] = []
    report["same_buffer_rgb_max_error"] = 0
    entry = build_hang_mugs()[0 if args.order == "a" else 1]
    report["entry_id"] = entry.entry_id
    faulthandler.enable()
    faulthandler.dump_traceback_later(180, repeat=True)

    def save():
        (args.output / "report.json").write_text(json.dumps(report, default=plain, indent=2) + "\n")

    def checkpoint(stage):
        env = adapter.env
        lm = env.scene_manager.layout_manager
        records = lm.get_layout_records(0, "Rigid")
        item = {
            "stage": stage,
            "result": adapter.check_success(entry),
            "native_reward": env.reward_manager.get_reward(),
            "objects": [
                {
                    "label": r["label"],
                    "asset": r["category_idx"],
                    "pose": lm.get_instance_pose(env_idx=0, label=r["label"], relative=False),
                    "linear_velocity": as_numpy(
                        lm.get_scene_object(0, r["inst_name"]).get_linear_velocity()
                    ),
                    "angular_velocity": as_numpy(
                        lm.get_scene_object(0, r["inst_name"]).get_angular_velocity()
                    ),
                }
                for r in records
            ],
        }
        obs = adapter._observe()
        for camera, frame in obs["vision"].items():
            Image.fromarray(frame["color"]).save(args.output / f"{stage}_{camera}.png")
        report["stages"].append(item)
        save()
        print("HANG_STAGE", json.dumps(item, default=plain), flush=True)

    try:
        adapter.reset(entry, args.seed)
        checkpoint("initial")
        assert not adapter.check_success(entry)["success"]
        from task.RoboDojo.tasks.hang_mugs_semantic import (
            HANG_FIXTURES,
            MUG_LABELS,
            hang_pose,
            pose,
            set_mug_fixture,
            settle_fixture,
            solve,
        )

        initial = adapter.get_state()
        env = adapter.env
        raw_step = env.sim_step
        ticks = 0

        def capture_frame():
            nonlocal encoder, video_frames
            obs = adapter._observe()
            native = env.obs_manager.get_obs(env_idx_list=[0])[0]
            for camera in adapter.capabilities.cameras:
                error = int(
                    np.abs(
                        obs["vision"][camera]["color"].astype(int)
                        - native["vision"][camera]["color"].astype(int)
                    ).max()
                )
                report["same_buffer_rgb_max_error"] = max(
                    report["same_buffer_rgb_max_error"], error
                )
                assert error == 0
            frame = np.concatenate(
                [obs["vision"][c]["color"] for c in adapter.capabilities.cameras], axis=1
            )
            if encoder is None:
                encoder = subprocess.Popen(
                    [
                        "ffmpeg",
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-y",
                        "-f",
                        "rawvideo",
                        "-pixel_format",
                        "rgb24",
                        "-video_size",
                        f"{frame.shape[1]}x{frame.shape[0]}",
                        "-framerate",
                        "25",
                        "-i",
                        "-",
                        "-c:v",
                        "libx264",
                        "-crf",
                        "20",
                        "-pix_fmt",
                        "yuv420p",
                        str(args.output / "predicate_fixture_NOT_robot.mp4"),
                    ],
                    stdin=subprocess.PIPE,
                )
            encoder.stdin.write(frame.tobytes())
            video_frames += 1

        def recorded_step(render=True):
            nonlocal ticks
            raw_step(render=render)
            ticks += 1
            if recording and ticks % max(1, round(0.04 / env.dt)) == 0:
                capture_frame()

        if args.video:
            env.sim_step = recorded_step
            recording = True
            settle_fixture(adapter, 0.4)

        try:
            solve(adapter, entry)
        finally:
            checkpoint("settled")
        before = {label: pose(env, label) for label in MUG_LABELS}
        settle_fixture(adapter, 3.0)
        checkpoint("persistence")
        report["persistence_position_drift_m"] = {
            label: float(np.linalg.norm(pose(env, label)[0] - before[label][0]))
            for label in MUG_LABELS
        }
        assert all(adapter.check_success(entry)["rubric"]["mug_hung"].values())
        assert adapter.check_success(entry)["success"]
        assert max(report["persistence_position_drift_m"].values()) < 0.005
        recording = False

        if args.negatives:
            cases = [
                *(f"missing_{label}" for label in MUG_LABELS),
                "off_rack",
                "arms_away",
                "reverse",
                "simultaneous",
            ]
            for case in cases:
                adapter.set_state(initial)
                env = adapter.env
                if case == "arms_away":
                    manager = env.robot_manager
                    config = manager.get_robot_by_arm_name("left_arm")
                    robot = manager.robot_key[manager.robot_list.index(config)]
                    q = robot.data.joint_pos.clone()
                    q[0, config.arm_joint_indices[0]] += 0.4
                    robot.write_joint_state_to_sim(q, robot.data.joint_vel * 0)
                    robot.set_joint_position_target(q)
                    env.sim.scene.write_data_to_sim()
                    env.sim.sim.forward()
                    env.sim.scene.update(0.0)
                labels = [env.labels[role] for role in env.mug_order]
                if case == "reverse":
                    labels.reverse()
                for label in labels:
                    if case == f"missing_{label}":
                        continue
                    hook, offset = HANG_FIXTURES[label]
                    p, q = hang_pose(env, label, hook, offset=offset)
                    if case == "off_rack":
                        p[0] += 0.3
                    set_mug_fixture(env, label, p, q)
                    if case != "simultaneous":
                        settle_fixture(adapter, 2.0)
                settle_fixture(adapter, 3.0)
                checkpoint(case)
                result = adapter.check_success(entry)
                expected = False
                valid = result["success"] == expected
                if case.startswith("missing_"):
                    missing = case.removeprefix("missing_")
                    valid &= result["rubric"]["mug_hung"] == {
                        label: label != missing for label in MUG_LABELS
                    }
                if case == "arms_away":
                    valid &= all(result["rubric"]["mug_hung"].values())
                    valid &= not result["rubric"]["arms_home"]
                if case in ("reverse", "simultaneous"):
                    valid &= all(result["rubric"]["mug_hung"].values())
                    valid &= not result["rubric"]["order_valid"]
                report["cases"].append(
                    {"case": case, "expected_success": expected, "passed": valid}
                )
                save()
                assert valid, f"Unexpected predicate result for {case}: {result}"
        report["passed"] = True
        report["video_frames"] = video_frames
        save()
        print("HANG_FIXTURE_PASSED", flush=True)
    except Exception as error:
        report["error"] = repr(error)
        traceback.print_exc()
        save()
    finally:
        if encoder is not None:
            encoder.stdin.close()
            encoder.wait()
        faulthandler.cancel_dump_traceback_later()
        adapter.close()


if __name__ == "__main__":
    main()
