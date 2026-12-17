"""Render continuous Composition rollouts and audit sequence and snapshot behavior."""

import argparse
import hashlib
import json
import pickle
import subprocess
import traceback
import zipfile
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image

from platforms.robotwin.adapter import RoboTwinAdapter
from platforms.robotwin.variants.instruct.composition import build
from xsteer.check_task import _same_state

from .composition_catalog import ORDERS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entry", required=True, choices=[e.entry_id for e in build()])
    parser.add_argument("--seed", type=int, default=100000)
    parser.add_argument(
        "--mode", choices=["guided", "wrong-order", "single-stage"], default="guided"
    )
    parser.add_argument("--stage", type=int, choices=range(3))
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.seed not in range(100000, 100020):
        parser.error("Only development seeds may be used by this oracle.")
    if (args.mode == "single-stage") != (args.stage is not None):
        parser.error("--stage is required exactly for single-stage mode.")
    args.output.mkdir(parents=True, exist_ok=False)
    entry = next(e for e in build() if e.entry_id == args.entry)
    report = dict(
        entry=entry.model_dump(mode="json"),
        entry_id=entry.entry_id,
        seed=args.seed,
        mode=args.mode,
        stage=args.stage,
        source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    )
    platform = Path(__file__).resolve().parents[1]
    sources = [
        *platform.glob("tasks/*.py"),
        *platform.glob("variants/instruct/*.py"),
        platform / "adapter.py",
        platform / "predicates.py",
        platform / "tasks/upstream.lock.json",
    ]
    with zipfile.ZipFile(
        args.output / "sources.zip", "w", compression=zipfile.ZIP_DEFLATED
    ) as archive:
        report["source_files"] = {}
        for path in sorted(sources):
            name = str(path.relative_to(platform))
            data = path.read_bytes()
            report["source_files"][name] = hashlib.sha256(data).hexdigest()
            archive.writestr("platforms/robotwin/" + name, data)
    adapter = RoboTwinAdapter()
    writer = None
    frames = []
    try:
        adapter.reset(entry, args.seed)
        env = adapter.env
        initial = adapter.get_state()
        report["initial_physics_sha256"] = hashlib.sha256(
            pickle.dumps(initial["physics"], protocol=5)
        ).hexdigest()
        report["initial_result"] = adapter.check_success(entry)
        Image.fromarray(adapter.frame()).save(args.output / "initial.png")
        if not args.no_video:
            writer = imageio.get_writer(
                args.output / "oracle.mp4",
                fps=10,
                codec="libx264",
                quality=7,
                macro_block_size=1,
                ffmpeg_params=["-movflags", "+faststart"],
            )

        def capture():
            if writer is not None:
                writer.append_data(adapter.frame())
            frames.append(
                dict(
                    step=env.evidence.steps,
                    results={c: env.evidence.result(c) for c in env.conditions},
                    objects={
                        k: np.r_[o.get_pose().p, o.get_pose().q].tolist()
                        for k, o in env.objects.items()
                    },
                    qpos=np.r_[
                        env.robot.left_entity.get_qpos(), env.robot.right_entity.get_qpos()
                    ].tolist(),
                )
            )

        capture()
        step = env.scene.step

        def record():
            step()
            if env.evidence.steps % 25 == 0:
                capture()

        env.scene.step = record
        import mplib
        from envs.robot.planner import build_oracle_planners

        with adapter.runtime():
            mplib.set_global_seed(args.seed)
            build_oracle_planners(env.robot, env.scene)
            env.configure_oracle()
            env.need_plan = True
            other = "B" if env.condition == "A" else "A"
            order = ORDERS[other] if args.mode == "wrong-order" else None
            env.play_once(order=order, only_stage=args.stage)
        for _ in range(500):
            env.scene.step()
        capture()
        report.update(
            result=adapter.check_success(entry),
            peer_result=env.evidence.result(other),
            plan_success=bool(env.plan_success),
            events=env.evidence.events,
            stage_goals=env.evidence.valid,
        )
        report["sequence"] = {
            k: dict(cursor=m.cursor, completed=m.completed, violation=m.violation)
            for k, m in env.evidence.monitors.items()
        }
        Image.fromarray(adapter.frame()).save(args.output / "final.png")
        final = adapter.get_state()
        adapter.set_state(initial)
        restored_initial = adapter.get_state()
        checks = dict(
            initial_equal=_same_state(initial, restored_initial),
            initial_unsolved=not adapter.check_success(entry)["success"],
        )
        adapter.set_state(final)
        restored_final = adapter.get_state()
        checks.update(
            final_equal=_same_state(final, restored_final),
            final_result_equal=adapter.check_success(entry) == report["result"],
        )
        report["snapshot_restore"] = checks
        report["snapshot_differences"] = {
            label: [key for key in saved if not _same_state(saved[key], restored[key])]
            for label, saved, restored in (
                ("initial", initial, restored_initial),
                ("final", final, restored_final),
            )
        }
        if not all(checks.values()):
            with (args.output / "snapshot-debug.pkl").open("wb") as stream:
                pickle.dump((initial, restored_initial, final, restored_final), stream)
        expected = (
            (report["result"]["success"] and not report["peer_result"]["success"])
            if args.mode == "guided"
            else (report["peer_result"]["success"] and not report["result"]["success"])
            if args.mode == "wrong-order"
            else report["stage_goals"][args.stage]
        )
        report["passed"] = bool(expected and all(checks.values()) and report["plan_success"])
    except Exception:
        report["error"] = traceback.format_exc()
        report["passed"] = False
        if adapter.env and hasattr(adapter.env, "evidence"):
            report["events"] = adapter.env.evidence.events
            report["result"] = adapter.env.evidence.result()
    finally:
        if writer is not None:
            writer.close()
        adapter.close()
    (args.output / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    (args.output / "frames.json").write_text(json.dumps(frames) + "\n")
    print(
        json.dumps(
            {
                k: report[k]
                for k in (
                    "entry_id",
                    "seed",
                    "mode",
                    "passed",
                    "result",
                    "error",
                    "snapshot_restore",
                )
                if k in report
            }
        ),
        flush=True,
    )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
