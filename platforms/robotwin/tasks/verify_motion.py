"""Render an actual Motion rollout with aligned per-frame physics and predicates."""

import argparse
import hashlib
import json
import pickle
import subprocess
import zipfile
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image

from platforms.robotwin.adapter import RoboTwinAdapter
from platforms.robotwin.variants.instruct.motion import build
from xsteer.check_task import _same_state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entry", required=True, choices=[e.entry_id for e in build()])
    parser.add_argument("--seed", type=int, default=100000)
    parser.add_argument(
        "--mode",
        choices=("guided", "direct", "open", "open-direct", "alternative"),
        default="guided",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    entry = next(e for e in build() if e.entry_id == args.entry)
    if args.mode == "alternative" and entry.base_task not in ("stamp_seal", "turn_switch"):
        parser.error("alternative is an obstacle-aware wrong-arm audit for seal/switch")
    if args.mode in ("open", "open-direct"):
        entry = entry.model_copy(
            update={"task_kwargs": {**entry.task_kwargs, "constraint_enabled": False}}
        )
    adapter = RoboTwinAdapter()
    report = dict(
        entry_id=entry.entry_id,
        instruction=entry.instruction,
        seed=args.seed,
        mode=args.mode,
        source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        fps=10,
        formal_acceptance=False,
        entry=entry.model_dump(mode="json"),
    )
    platform = Path(__file__).resolve().parents[1]
    sources = [*platform.joinpath("tasks").glob("*.py")]
    sources += [platform / name for name in ("adapter.py", "predicates.py", "upstream.py")]
    sources += list(platform.joinpath("variants/instruct").glob("*.py"))
    sources += [platform / "tasks/upstream.lock.json"]
    source_data = {str(p.relative_to(platform)): p.read_bytes() for p in sorted(sources)}
    report["source_files"] = {
        name: hashlib.sha256(data).hexdigest() for name, data in source_data.items()
    }
    archive = args.output / "sources.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for name, data in source_data.items():
            bundle.writestr("platforms/robotwin/" + name, data)
    report["source_archive"] = dict(
        file=archive.name, sha256=hashlib.sha256(archive.read_bytes()).hexdigest()
    )
    states, steps, rubrics, robot_qpos = [], [], [], []
    joint_states = {}
    writer = None
    try:
        adapter.reset(entry, args.seed)
        env = adapter.env
        report["asset_selection"] = {
            key: int(value) if isinstance(value, np.integer) else value
            for key, value in vars(env).items()
            if key.endswith(("_id", "model_name", "modelname"))
            and isinstance(value, (str, int, np.integer))
        }
        report["initial_result"] = adapter.check_success(entry)
        initial_state = adapter.get_state()
        report["initial_physics_sha256"] = hashlib.sha256(
            pickle.dumps(initial_state["physics"], protocol=5)
        ).hexdigest()
        report["physics_hash_encoding"] = "Python pickle protocol 5 (hash only)"
        for name, obj in env.objects.items():
            if hasattr(obj.actor, "get_qpos"):
                joint_states[name] = []
        report["objects"] = {
            k: np.r_[obj.get_pose().p, obj.get_pose().q].tolist() for k, obj in env.objects.items()
        }
        Image.fromarray(adapter.frame()).save(args.output / "initial.png")
        writer = imageio.get_writer(
            args.output / "oracle.mp4",
            fps=10,
            codec="libx264",
            quality=7,
            macro_block_size=1,
            ffmpeg_params=["-movflags", "+faststart"],
        )

        def capture():
            frame = adapter.frame()
            writer.append_data(frame)
            steps.append(env.evidence.steps)
            states.append(
                np.concatenate(
                    [np.r_[obj.get_pose().p, obj.get_pose().q] for obj in env.objects.values()]
                )
            )
            rubrics.append(adapter.check_success(entry))
            robot_qpos.append(
                np.r_[env.robot.left_entity.get_qpos(), env.robot.right_entity.get_qpos()]
            )
            for name, values in joint_states.items():
                values.append(env.objects[name].actor.get_qpos().copy())

        capture()
        step = env.scene.step

        def record():
            step()
            if env.evidence.steps % 25 == 0:
                capture()

        env.scene.step = record
        try:
            import mplib
            from envs.robot.planner import build_oracle_planners

            with adapter.runtime():
                mplib.set_global_seed(args.seed)
                build_oracle_planners(env.robot, env.scene)
                # Keep the same planning backend in every condition. Direct
                # controls ignore planning obstacles but retain physical ones.
                env.configure_oracle()
                if args.mode in ("direct", "open-direct") and entry.base_task not in (
                    "place_fan",
                    "move_playingcard_away",
                ):
                    env.plan_direct_carry()
                env.need_plan = True
                env.play_once(direct=args.mode in ("direct", "open-direct", "alternative"))
            # Match tasks.solve: allow up to five seconds for a released object
            # to settle, with at least two seconds observed before early exit.
            for step_index in range(1250):
                env.scene.step()
                if step_index >= 499 and env.evidence.result()["success"]:
                    break
        except Exception as exc:
            report["oracle_error"] = repr(exc)
        capture()
        report["result"] = adapter.check_success(entry)
        report["plan_success"] = bool(env.plan_success)
        report["events"] = env.evidence.events
        report["obstacle_hits"] = env.evidence.obstacle_hits
        report["final_objects"] = {
            k: np.r_[obj.get_pose().p, obj.get_pose().q].tolist() for k, obj in env.objects.items()
        }
        Image.fromarray(adapter.frame()).save(args.output / "final.png")
        np.savez_compressed(
            args.output / "trace.npz",
            steps=steps,
            object_pose=states,
            object_names=list(env.objects),
            robot_qpos=robot_qpos,
            **{name + "_qpos": values for name, values in joint_states.items()},
        )
        (args.output / "frames.json").write_text(json.dumps(dict(steps=steps, predicates=rubrics)))
        final_state = adapter.get_state()
        adapter.set_state(initial_state)
        initial_restored = _same_state(initial_state, adapter.get_state())
        initial_unsolved = not adapter.check_success(entry)["success"]
        adapter.set_state(final_state)
        report["snapshot_restore"] = {
            "initial_equal": initial_restored,
            "initial_unsolved": initial_unsolved,
            "final_equal": _same_state(final_state, adapter.get_state()),
            "final_result_equal": adapter.check_success(entry) == report["result"],
        }
    except Exception as exc:
        import traceback

        traceback.print_exc()
        report["error"] = repr(exc)
    finally:
        if writer is not None:
            writer.close()
        adapter.close()
    (args.output / "result.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report.get("result", report)))
    passed = (
        report.get("result", {}).get("success")
        and report.get("plan_success")
        and all(report.get("snapshot_restore", {"missing": False}).values())
        and not report.get("oracle_error")
        and not report.get("error")
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
