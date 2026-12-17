"""Run the experimental privileged IK expert and preserve every physical attempt."""

from __future__ import annotations

import argparse
import faulthandler
import json
import subprocess
import traceback
from pathlib import Path

import numpy as np

from platforms.robodojo.adapter import RoboDojoAdapter
from platforms.robodojo.tasks.deposit_coin_motion import (
    DepositCoinMotionExpert,
    ObstacleSpec,
)
from platforms.robodojo.tools.deposit_coin_settings import save_settings
from platforms.robodojo.variants.instruct.motion import make_entry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--length", type=float, default=ObstacleSpec.length)
    parser.add_argument("--width", type=float, default=ObstacleSpec.width)
    parser.add_argument("--height", type=float, default=ObstacleSpec.height)
    parser.add_argument("--handover-y", type=float, default=-0.17)
    parser.add_argument(
        "--handover-lift",
        type=float,
        default=None,
        help="Manual debugging override in metres; default selects a route from obstacle geometry",
    )
    parser.add_argument("--settings-only", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    faulthandler.enable()
    faulthandler.dump_traceback_later(120, repeat=True)
    if args.output.exists():
        parser.error("Use a new output directory for each attempt")
    entry = make_entry(length=args.length, width=args.width, height=args.height, seeds=(args.seed,))
    args.output.mkdir(parents=True)
    (args.output / "entry.json").write_text(entry.model_dump_json(indent=2))
    adapter = RoboDojoAdapter()
    expert, video = None, None
    actions, coin_poses, tcp_poses, phases, measured_joints = [], [], [], [], []
    left_poses, right_poses, bank_poses = [], [], []
    metrics = {"physical_task_success": False, "mode": "motion", "seed": args.seed}
    exit_code = 1
    try:
        from PIL import Image

        adapter.reset(entry, args.seed)
        metrics["layout_provenance"] = getattr(adapter.env, "motion_layout_provenance", None)
        assert not adapter.check_success(entry)["success"]
        save_settings(adapter, args.output)
        np.savez_compressed(
            args.output / "initial_poses.npz", **adapter.privileged_state().object_pose
        )
        Image.fromarray(adapter.frame()).save(args.output / "initial.png")
        height, width = adapter.frame().shape[:2]
        video = subprocess.Popen(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pixel_format",
                "rgb24",
                "-video_size",
                f"{width}x{height}",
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
                str(args.output / "head.mp4"),
            ],
            stdin=subprocess.PIPE,
        )

        def record(phase, action):
            state = adapter.privileged_state()
            frame = adapter.frame()
            if not phases or phases[-1] != phase:
                Image.fromarray(frame).save(args.output / f"{len(actions):03d}_{phase}.png")
                print(
                    "PHASE",
                    phase,
                    "step",
                    len(actions),
                    "coin",
                    state.object_pose["coin0"],
                    flush=True,
                )
            phases.append(phase)
            actions.append(action)
            coin_poses.append(state.object_pose["coin0"].copy())
            tcp_poses.append(state.ee_pose[expert.arm].copy())
            left_poses.append(state.ee_pose["left"].copy())
            right_poses.append(state.ee_pose["right"].copy())
            bank_poses.append(state.object_pose["piggy_bank"].copy())
            measured_joints.append(adapter.noop_action().copy())
            video.stdin.write(frame.tobytes())

        expert = DepositCoinMotionExpert(
            adapter,
            entry,
            record,
            handover_y=args.handover_y,
            handover_lift=args.handover_lift,
        )
        if args.settings_only:
            metrics["physical_task_success"] = None
            metrics["settings_only"] = True
            exit_code = 0
        else:
            metrics.update(expert.solve())
        if not args.settings_only:
            metrics["physical_task_success"] = bool(adapter.check_success(entry)["success"])
            exit_code = 0 if metrics["physical_task_success"] else 2
    except Exception:
        metrics["error"] = traceback.format_exc()
        print(metrics["error"], flush=True)
        if expert is not None:
            metrics.update(expert.metrics)
            metrics["failed_phase"] = expert.phase
    finally:
        faulthandler.cancel_dump_traceback_later()
        metrics["actions_executed"] = len(actions)
        metrics["requested_controller"] = "bimanual"
        metrics["bimanual_task_success"] = (
            bool(metrics.get("physical_task_success") and metrics.get("handover_verified"))
            if not args.settings_only
            else None
        )
        metrics["exit_code"] = exit_code
        np.save(args.output / "actions.npy", np.asarray(actions).reshape(-1, 14))
        np.savez_compressed(
            args.output / "trajectory.npz",
            coin_pose=np.asarray(coin_poses),
            tcp_pose=np.asarray(tcp_poses),
            phase=np.asarray(phases),
            measured_joints=np.asarray(measured_joints),
            left_tcp_pose=np.asarray(left_poses),
            right_tcp_pose=np.asarray(right_poses),
            bank_pose=np.asarray(bank_poses),
        )
        if adapter._entry is not None:
            from PIL import Image

            Image.fromarray(adapter.frame()).save(args.output / "final.png")
            metrics["native_result"] = adapter.check_success(entry)
        if video is not None:
            video.stdin.close()
            metrics["video_exit_code"] = video.wait()
        (args.output / "result.json").write_text(json.dumps(metrics, indent=2) + "\n")
        print(json.dumps(metrics, indent=2), flush=True)
        # AppLauncher owns the app here and Kit may exit Python from app.close().
        if exit_code:
            import atexit
            import os

            atexit.register(lambda: os._exit(exit_code))
        adapter.close()
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
