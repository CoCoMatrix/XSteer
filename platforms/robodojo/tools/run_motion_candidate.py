"""Render or physically solve one Motion candidate, preserving unsuccessful attempts.

This complements the shared check_task_isaac acceptance tool with videos, scene
settings and action/state trajectories. It does not replace the shared checker.
"""

import argparse
import hashlib
import json
import subprocess
import traceback
from dataclasses import asdict
from pathlib import Path

import numpy as np

from platforms.robodojo.adapter import RoboDojoAdapter
from platforms.robodojo.tools.deposit_coin_settings import save_settings
from platforms.robodojo.variants.instruct.motion import make_motion_entries

EXPERTS = {
    "hang_mugs": "HangMugsExpert",
    "insert_key": "InsertKeyExpert",
    "plug_in_charger": "ChargerExpert",
    "put_bottles_into_dustbin": "BottlesExpert",
    "sort_nesting_dolls_by_size": "DollsExpert",
    "stack_bowls": "BowlsExpert",
    "push_T": "PushTExpert",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=EXPERTS, required=True)
    parser.add_argument("--half", choices=("upper", "lower"), default="upper")
    parser.add_argument("--kwargs", default="{}", help="Task constructor overrides as JSON")
    parser.add_argument("--scene-only", action="store_true")
    parser.add_argument(
        "--expert-options", default="{}", help="Debug grasp options, preserved in result"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Each attempt must use a new output directory")
    entry = next(
        e
        for e in make_motion_entries()
        if e.base_task == args.task
        and (args.task != "put_bottles_into_dustbin" or e.task_kwargs["grasp_half"] == args.half)
    )
    entry = entry.model_copy(
        update={"task_kwargs": {**entry.task_kwargs, **json.loads(args.kwargs)}}
    )
    args.output.mkdir(parents=True)
    adapter, expert, video = RoboDojoAdapter(), None, None
    actions, phases, states, measured_joints = [], [], [], []
    result = {
        "task": entry.task,
        "mode": "motion",
        "scene_only": args.scene_only,
        "physical_task_success": False,
        "teleport": False,
    }
    result["expert_options"] = json.loads(args.expert_options)
    platform_root = Path(__file__).resolve().parents[1]
    source_paths = [
        platform_root / "tasks" / name
        for name in (
            args.task + "_motion.py",
            "_motion_scene.py",
            "_motion_layout.py",
            "_motion_control.py",
            "_motion_robot.py",
            "_motion_geometry.py",
        )
    ]
    source_paths += [Path(__file__).resolve(), platform_root / "adapter.py"]
    result["source_sha256"] = {
        str(path.relative_to(platform_root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in source_paths
    }
    exit_code = 1
    try:
        from importlib import import_module

        from PIL import Image

        adapter.reset(entry, 0)
        result["native_instruction"] = adapter.env.gen_instruction(0)[0]
        result["layout_provenance"] = getattr(adapter.env, "motion_layout_provenance", None)
        (args.output / "entry.json").write_text(entry.model_dump_json(indent=2))
        save_settings(adapter, args.output)
        boxes = [asdict(b) for b in getattr(adapter.env, "motion_boxes", [])]
        if boxes:
            from pxr import UsdPhysics

            sm = adapter.env.scene_manager
            for box in boxes:
                prim = sm.stage.GetPrimAtPath(f"{sm.env_roots[0]}/xsteer_motion/{box['name']}")
                box["static_collider"] = bool(
                    prim.HasAPI(UsdPhysics.CollisionAPI)
                    and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
                    and not prim.HasAPI(UsdPhysics.RigidBodyAPI)
                )
        (args.output / "added_geometry.json").write_text(json.dumps(boxes, indent=2))
        np.savez_compressed(
            args.output / "initial_poses.npz", **adapter.privileged_state().object_pose
        )
        Image.fromarray(adapter.frame()).save(args.output / "initial.png")
        result["initial_success"] = adapter.check_success(entry)
        if result["initial_success"]["success"]:
            raise RuntimeError("Task is already successful at reset")
        frame = adapter.frame()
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
                str(args.output / "head.mp4"),
            ],
            stdin=subprocess.PIPE,
        )

        def record(phase, action):
            state = adapter.privileged_state()
            frame = adapter.frame()
            if not phases or phases[-1] != phase:
                Image.fromarray(frame).save(args.output / f"{len(actions):04d}_{phase}.png")
                for name, sensor in adapter._obs["vision"].items():
                    Image.fromarray(sensor["color"]).save(
                        args.output / f"{len(actions):04d}_{phase}_{name}.png"
                    )
                print("PHASE", phase, "step", len(actions), flush=True)
            phases.append(phase)
            actions.append(action.copy())
            measured_joints.append(adapter.noop_action().copy())
            states.append(
                {**state.object_pose, **{f"tcp_{k}": v for k, v in state.ee_pose.items()}}
            )
            video.stdin.write(frame.tobytes())

        expert_module = import_module(f"task.RoboDojo.tasks.{args.task}_motion")
        expert = getattr(expert_module, EXPERTS[args.task])(
            adapter, entry, record, options=result["expert_options"]
        )
        if args.scene_only:
            expert.phase = "scene_noop"
            expert.hold(10)
            result["scene_rendered"] = True
            result["physical_task_success"] = None
            exit_code = 0
        else:
            result.update(expert.solve())
            result["physical_task_success"] = bool(adapter.check_success(entry)["success"])
            exit_code = 0 if result["physical_task_success"] else 2
    except Exception:
        result["error"] = traceback.format_exc()
        print(result["error"], flush=True)
        if expert is not None:
            result.update(expert.metrics)
            result["failed_phase"] = expert.phase
    finally:
        result["actions_executed"] = len(actions)
        result["exit_code"] = exit_code
        np.save(args.output / "actions.npy", np.asarray(actions).reshape(-1, 14))
        if states:
            np.savez_compressed(
                args.output / "trajectory.npz",
                phase=np.asarray(phases),
                measured_joints=np.asarray(measured_joints),
                **{k: np.asarray([s[k] for s in states]) for k in states[0]},
            )
        if adapter._entry is not None:
            from PIL import Image

            try:
                Image.fromarray(adapter.frame()).save(args.output / "final.png")
                result["native_result"] = adapter.check_success(entry)
            except Exception:
                result["finalization_error"] = traceback.format_exc()
        if video is not None:
            video.stdin.close()
            result["video_exit_code"] = video.wait()
        (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2), flush=True)
        # Native Kit close may call exit(0); record the authoritative result first.
        adapter.close()
    raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
