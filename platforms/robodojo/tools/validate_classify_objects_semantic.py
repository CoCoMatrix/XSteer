"""Run real Isaac predicate fixtures and save clearly labeled review evidence."""

import argparse
import faulthandler
import json
import subprocess
import traceback
from pathlib import Path

import numpy as np
from PIL import Image

from platforms.robodojo.adapter import RoboDojoAdapter
from platforms.robodojo.variants.instruct.semantic import build_classify_objects as build


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    faulthandler.enable()
    faulthandler.dump_traceback_later(180, repeat=True)
    adapter = RoboDojoAdapter()
    report = {
        "scope": "state-setting predicate fixtures with real settling; NOT robot grasp/place",
        "seed": args.seed,
        "episodes": [],
        "same_buffer_rgb_max_error": 0,
        "same_buffer_state_max_error": 0.0,
    }
    try:
        entries = build()
        for entry in entries[:1] if args.smoke_only else entries:
            obs = adapter.reset(entry, args.seed)
            env = adapter.env
            suffix = entry.entry_id.rsplit("-", 1)[-1]
            run_dir = args.output / suffix
            run_dir.mkdir(exist_ok=True)
            for camera, frame in obs["vision"].items():
                Image.fromarray(frame["color"]).save(run_dir / f"initial_{camera}.png")
            print(
                "SCENE_READY",
                json.dumps(
                    {
                        "entry": entry.entry_id,
                        "objects": {
                            label: {
                                "category": r["category"],
                                "bbox": env._bboxes[label].tolist(),
                                "pose": np.r_[env._pose(label)[0], env._pose(label)[1]].tolist(),
                            }
                            for label, r in env._records.items()
                        },
                        "initial_result": adapter.check_success(entry),
                    }
                ),
                flush=True,
            )
            assert not adapter.check_success(entry)["success"]
            for _ in range(10):
                adapter.step(adapter.noop_action())
            assert not adapter.check_success(entry)["success"]
            from task.RoboDojo.tasks.classify_objects_semantic import place_fixture

            frames = []
            raw_step = adapter.step

            def record_step(action, raw_step=raw_step, frames=frames):
                obs = raw_step(action)
                native = adapter.env.obs_manager.get_obs(env_idx_list=[0])[0]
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
                    assert error == 0, camera
                for key, value in obs["state"].items():
                    error = float(
                        np.abs(np.asarray(value) - np.asarray(native["state"][key])).max()
                    )
                    report["same_buffer_state_max_error"] = max(
                        report["same_buffer_state_max_error"], error
                    )
                    assert error == 0, key
                assert adapter.check_success(adapter._entry)["success"] == bool(
                    adapter.env.reward_manager.get_reward()[0] > 0.999
                )
                frames.append(
                    np.concatenate(
                        [obs["vision"][cam]["color"] for cam in adapter.capabilities.cameras],
                        axis=1,
                    )
                )
                return obs

            adapter.step = record_step
            labels = []
            mapping = {"pen": "basket0", "action_camera": "basket1", "toy_car": "basket2"}
            try:
                for category in env.category_order:
                    group = sorted(
                        label for label, r in env._records.items() if r["category"] == category
                    )
                    for slot, label in enumerate(group):
                        result = place_fixture(adapter, label, mapping[category], slot, len(group))
                        labels.append({"label": label, "result": result})
                        print("PLACED", label, json.dumps(result), flush=True)
                        Image.fromarray(adapter.frame()).save(run_dir / f"after_{label}.png")
                success = adapter.check_success(entry)
                report["episodes"].append(
                    {
                        "entry_id": entry.entry_id,
                        "placements": labels,
                        "final": success,
                        "events": env.placement_history.events,
                    }
                )
                Image.fromarray(adapter.frame()).save(run_dir / "final.png")
                (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
            finally:
                adapter.step = raw_step
                if frames:
                    frame = frames[0]
                    proc = subprocess.Popen(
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
                            "18",
                            "-pix_fmt",
                            "yuv420p",
                            str(run_dir / "predicate_fixture_NOT_robot.mp4"),
                        ],
                        stdin=subprocess.PIPE,
                    )
                    for frame in frames:
                        proc.stdin.write(frame.tobytes())
                    proc.stdin.close()
                    if proc.wait() != 0:
                        raise RuntimeError("Video encoding failed")
            assert success["success"], success
            if not args.smoke_only:
                snapshot = adapter.get_state()
                peer = next(e for e in entries if e.entry_id != entry.entry_id)
                adapter.reset(peer, args.seed)
                adapter.set_state(snapshot)
                result = adapter.check_success(peer)
                assert not result["success"], result
                report["episodes"][-1]["peer_rejected"] = result
                (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print("VALIDATION_COMPLETE", json.dumps(report), flush=True)
    except Exception as error:
        report["error"] = repr(error)
        (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        traceback.print_exc()
        raise
    finally:
        faulthandler.cancel_dump_traceback_later()
        adapter.close()


if __name__ == "__main__":
    main()
