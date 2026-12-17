"""Physical predicate fixtures for held, ordered pen insertion; not robot rollouts."""

import argparse
import faulthandler
import json
import subprocess
import traceback
from pathlib import Path

import numpy as np
from PIL import Image

from platforms.robodojo.adapter import RoboDojoAdapter, as_numpy
from platforms.robodojo.variants.instruct.semantic import build_fill_pen_holder


def plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, set):
        return sorted(value)
    raise TypeError(type(value).__name__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--entry", choices=["a", "b"], default="a")
    parser.add_argument("--negatives", action="store_true")
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        "passed": False,
        "scope": "state fixtures with physical settling; NOT robot rollout",
        "seed": args.seed,
        "stages": [],
        "cases": [],
        "same_buffer_rgb_max_error": 0,
        "same_buffer_state_max_error": 0.0,
        "native_adapter_mismatches": 0,
    }
    adapter = RoboDojoAdapter()
    encoder = None
    faulthandler.enable()
    faulthandler.dump_traceback_later(180, repeat=True)

    def save():
        (args.output / "report.json").write_text(json.dumps(report, default=plain, indent=2) + "\n")

    def checkpoint(stage):
        env = adapter.env
        item = {
            "stage": stage,
            "result": adapter.check_success(entry),
            "events": env.insertion_history.snapshot()["events"],
            "holder_pose": env._pose("pen_holder"),
            "hands": env._hands(),
            "pens": {
                label: {
                    "pose": env._pose(label),
                    "linear_velocity": as_numpy(env._object(label).get_linear_velocity()),
                    "angular_velocity": as_numpy(env._object(label).get_angular_velocity()),
                    "native_checks": [env.reward_manager.check_once(c, 0) for c in checks],
                }
                for label, checks in env._pen_checks.items()
            },
        }
        report["stages"].append(item)
        Image.fromarray(adapter.frame()).save(args.output / f"{stage}.png")
        save()
        print("FIXTURE_STAGE", json.dumps(item, default=plain), flush=True)

    try:
        entry = next(e for e in build_fill_pen_holder() if e.entry_id.endswith(f"-{args.entry}"))
        report["entry_id"] = entry.entry_id
        obs = adapter.reset(entry, args.seed)
        for camera, frame in obs["vision"].items():
            Image.fromarray(frame["color"]).save(args.output / f"initial_{camera}.png")
        assert not adapter.check_success(entry)["success"]
        from task.RoboDojo.tasks.fill_pen_holder_semantic import (
            hold_holder_fixture,
            place_pen_fixture,
            return_holder_fixture,
            settle_fixture,
        )

        raw_step = adapter.step

        def record_step(action):
            nonlocal encoder
            obs = raw_step(action)
            native_obs = adapter.env.obs_manager.get_obs(env_idx_list=[0])[0]
            for camera in adapter.capabilities.cameras:
                error = int(
                    np.abs(
                        obs["vision"][camera]["color"].astype(int)
                        - native_obs["vision"][camera]["color"].astype(int)
                    ).max()
                )
                report["same_buffer_rgb_max_error"] = max(
                    report["same_buffer_rgb_max_error"], error
                )
                assert error == 0
            for key, value in obs["state"].items():
                error = float(
                    np.abs(np.asarray(value) - np.asarray(native_obs["state"][key])).max()
                )
                report["same_buffer_state_max_error"] = max(
                    report["same_buffer_state_max_error"], error
                )
                assert error == 0
            native_success = bool(adapter.env.reward_manager.get_reward()[0] > 0.999)
            if native_success != adapter.check_success(entry)["success"]:
                report["native_adapter_mismatches"] += 1
                raise AssertionError("Native/adapter success disagreement")
            if args.video:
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
            return obs

        adapter.step = record_step
        settle_fixture(adapter, adapter.noop_action(), 10)
        assert not adapter.check_success(entry)["success"]
        initial = adapter.get_state()
        initial_holder = adapter.env._pose("pen_holder")
        cases = (
            ["positive"]
            if not args.negatives
            else [
                "no_pickup",
                "wrong_order",
                "simultaneous",
                "missing_pen",
                "early_return",
                "upside_down",
            ]
        )
        for case in cases:
            if args.negatives:
                adapter.set_state(initial)
            env = adapter.env
            order = env.category_order[::-1] if case == "wrong_order" else env.category_order
            action = adapter.noop_action() if case == "no_pickup" else hold_holder_fixture(adapter)
            checkpoint(f"{case}_holder")
            labels = [
                label
                for category in order
                for label in sorted(env._pens)
                if env._pens[label]["category"] == category
            ]
            for index, label in enumerate(labels):
                if case == "missing_pen" and index == len(labels) - 1:
                    continue
                place_pen_fixture(
                    adapter,
                    label,
                    action,
                    inverted=case == "upside_down" and index == len(labels) - 1,
                    steps=0 if case == "simultaneous" else 30,
                )
                if case == "early_return" and index == 0:
                    action = return_holder_fixture(adapter, initial_holder, action)
                if case == "positive":
                    checkpoint(f"after_{label}")
            if case == "simultaneous":
                settle_fixture(adapter, action, 30)
            if case == "positive":
                filling = adapter.check_success(entry)
                assert filling["rubric"]["filled_in_order"], filling
                assert not filling["success"], "Held holder must be put back before success"
            if case not in {"missing_pen", "upside_down"}:
                return_holder_fixture(adapter, initial_holder, action)
            result = adapter.check_success(entry)
            checkpoint(case)
            assert result["success"] is (case == "positive"), (case, result)
            if case in {"no_pickup", "wrong_order", "simultaneous", "early_return"}:
                assert not result["rubric"]["order_valid"], (case, result)
            if case in {"missing_pen", "upside_down"}:
                assert not all(result["rubric"]["category_complete"].values()), (case, result)
            state = env.get_task_state()
            for _ in range(10):
                assert adapter.check_success(entry) == result
            assert env.get_task_state() == state
            report["cases"].append(
                {"case": case, "result": result, "events": state["history"]["events"]}
            )
            save()
        adapter.set_state(initial)
        assert adapter.env.insertion_history.events == []
        assert not adapter.check_success(entry)["success"]
        report["snapshot_clears_history"] = True
        report["passed"] = True
        save()
        print("VALIDATION_COMPLETE", flush=True)
    except Exception as error:
        report["error"] = repr(error)
        save()
        traceback.print_exc()
    finally:
        if encoder is not None:
            encoder.stdin.close()
            if encoder.wait() != 0:
                report["passed"] = False
                report["video_error"] = True
                save()
        faulthandler.cancel_dump_traceback_later()
        adapter.close()


if __name__ == "__main__":
    main()
