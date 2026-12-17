"""Native/adapter task parity, with optional stack_bowls predicate fixtures."""

# ruff: noqa: E402
import argparse
import faulthandler
import json
from copy import deepcopy
from pathlib import Path

import numpy as np

from platforms.robodojo.adapter import (
    ExternalActions,
    RoboDojoAdapter,
    build_config,
    warmup_render_assets,
)
from xsteer.schema.suite import SuiteEntry

parser = argparse.ArgumentParser()
parser.add_argument("--mode", choices=["native", "adapter"], required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--steps", type=int, default=75)
parser.add_argument("--repeat-reset", action="store_true")
parser.add_argument("--task", default="stack_bowls")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--layout-set", type=int, default=0)
parser.add_argument("--switch-task", help="Adapter only: test A -> B -> A in the same application")
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)

from env.camera_manager.capture.render_sync import zero_delay_kit_args
from isaaclab.app import AppLauncher

faulthandler.enable()
faulthandler.dump_traceback_later(90, repeat=True)
app = AppLauncher(
    headless=True, enable_cameras=True, device="cuda:0", kit_args=zero_delay_kit_args()
).app

from PIL import Image
from src.eval_client.eval_env import create_eval_env

entry = SuiteEntry(
    entry_id=f"robodojo-{args.task}-interface-validation",
    platform="robodojo",
    track="instruct",
    split="standard",
    base_task=args.task,
    task=args.task,
    task_kwargs={"layout_set": args.layout_set},
    seeds=[args.seed],
    reference_plan=[
        {
            "subtask": args.task,
            "target_ids": [],
            "predicate": "native_" + args.task,
        }
    ],
)
env = None
failure = None
try:
    adapter = None
    if args.mode == "adapter":
        adapter = RoboDojoAdapter(app=app)
        obs = adapter.reset(entry, args.seed)
        env = adapter.env
    else:
        env = create_eval_env(
            build_config(args.task, args.layout_set), app, model_client=ExternalActions()
        )
        env.reset(seed=[args.seed])
        env.run_reward()
        env.reward_manager.step()
        warmup_render_assets(env)
        env.obs_manager.render_for_capture()
        obs = deepcopy(env.obs_manager.get_obs([0])[0])

    # Independent reference extraction for rigid-object tasks. Non-rigid tasks
    # need a separate reference validation; do not silently skip their objects.
    records = env.scene_manager.layout_manager.object_records_by_type
    labels = [
        record["label"]
        for record in records["Rigid"].layout_records_by_env[0]
        if record.get("label") is not None
    ]
    assert labels, "This parity runner requires labeled rigid objects"
    cameras = list(env.camera_manager.camera_names[0])

    # Independent native state extraction, intentionally not using adapter helpers.
    def native_state():
        state = {}
        rm = env.robot_manager
        for robot in rm.robot_list:
            state[robot.arm_name + "/joints"] = rm.get_joint(robot)[0]
            state[robot.arm_name + "/link6"] = rm.get_real_endpose(robot, is_relative=False)[0]
            state[robot.arm_name + "/fingers"] = rm.get_end_effector_real_val(robot)[0]
        for label in labels:
            p, q = env.scene_manager.layout_manager.get_instance_pose(
                label=label, env_idx=0, relative=False
            )
            state[label] = np.r_[np.asarray(p).ravel(), np.asarray(q).ravel()]
        for i, name in enumerate(cameras):
            state[name + "/T_native"] = env.camera_manager.get_camera_extrinsics(i, 0)
            state[name + "/K"] = env.camera_manager.get_camera_intrinsics(i, 0)
        return {k: np.asarray(v).copy() for k, v in state.items()}

    initial = native_state()
    q0 = np.r_[initial["left_arm/joints"], 1.0, initial["right_arm/joints"], 1.0]
    trajectory = []
    for i in range(args.steps):
        a = q0.copy()
        # Small smooth wrist motion, clear of the bowls; exercise both grippers as well.
        phase = 2 * np.pi * (i + 1) / args.steps
        a[5] += 0.12 * np.sin(phase)
        a[12] -= 0.10 * np.sin(phase)
        a[6] = a[13] = 0.7 + 0.3 * np.cos(phase)
        trajectory.append(a)
    np.save(args.output / "actions.npy", trajectory)
    all_states = {}
    metrics = {
        "mode": args.mode,
        "steps": args.steps,
        "seed": args.seed,
        "task": args.task,
        "layout_set": args.layout_set,
        "object_labels": labels,
        "cameras": cameras,
        "same_buffer_max_error": 0,
        "raw_rgba_max_error": 0,
        "success": [],
        "privileged_checks": [],
        "frame_checks": [],
    }
    frames = []

    def capture(index, obs):
        # No rendering between these reads: all paths must see the identical RTX frame.
        official = env.obs_manager.get_obs([0])[0]
        strips = []
        for cam_id, name in enumerate(cameras):
            rgb = np.asarray(obs["vision"][name]["color"]).copy()
            native_rgb = np.asarray(official["vision"][name]["color"])
            raw = (
                env.capture_manager.tiled_cameras[cam_id]
                ._annotators["rgba"]
                .get_data(device="cuda")
                .numpy()
            )
            raw = np.asarray(raw).reshape(*rgb.shape[:2], 4)[..., :3]
            e = int(np.abs(rgb.astype(int) - native_rgb.astype(int)).max())
            eraw = int(np.abs(rgb.astype(int) - raw.astype(int)).max())
            metrics["same_buffer_max_error"] = max(e, metrics["same_buffer_max_error"])
            metrics["raw_rgba_max_error"] = max(eraw, metrics["raw_rgba_max_error"])
            assert e == eraw == 0, (name, e, eraw)
            strips.append(rgb)
            if index in (0, args.steps // 2, args.steps):
                Image.fromarray(rgb).save(args.output / f"{index:03d}_{name}.png")
        frames.append(np.concatenate(strips, axis=1))
        st = native_state()
        for k, v in st.items():
            all_states.setdefault(k, []).append(v)
        for k, v in obs["state"].items():
            assert np.array_equal(v, official["state"][k]), k
        reward = bool(env.reward_manager.get_reward()[0] > 0.999)
        metrics["success"].append(reward)
        if adapter:
            assert adapter.check_success(entry)["success"] == reward
            assert np.array_equal(adapter.frame(), obs["vision"]["cam_head"]["color"])
            metrics["frame_checks"].append(True)
            privileged = adapter.privileged_state()
            from transforms3d.quaternions import quat2mat

            for arm in ("left", "right"):
                link = st[arm + "_arm/link6"]
                tcp = link[:3] + quat2mat(link[3:]) @ np.array([0.145, 0, 0])
                assert np.allclose(privileged.ee_pose[arm][:3], tcp, atol=1e-7)
                assert np.allclose(privileged.ee_pose[arm][3:], link[3:])
                measured = st[arm + "_arm/fingers"][0]
                assert (
                    abs(privileged.gripper[arm] - np.clip((measured + 0.01) / 0.054, 0, 1)) < 1e-6
                )
            for name in cameras:
                assert np.allclose(
                    privileged.cameras[name].T_world_cam,
                    st[name + "/T_native"] @ np.diag([1, -1, -1, 1]),
                )
            for label in labels:
                assert np.array_equal(privileged.object_pose[label], st[label])
            assert privileged.t == index
            metrics["privileged_checks"].append(True)
        if index % 25 == 0:
            print("VALIDATION_FRAME", args.mode, index, flush=True)

    capture(0, obs)
    for index, action in enumerate(trajectory, 1):
        if adapter:
            obs = adapter.step(action)
        else:
            # Construct native actions independently of RoboDojoAdapter.native_action.
            env.take_action(
                {
                    "left_arm_joint_state": action[:6].tolist(),
                    "left_ee_joint_state": [float(action[6])],
                    "right_arm_joint_state": action[7:13].tolist(),
                    "right_ee_joint_state": [float(action[13])],
                }
            )
            env.obs_manager.render_for_capture()
            obs = deepcopy(env.obs_manager.get_obs([0])[0])
        capture(index, obs)

    np.savez_compressed(
        args.output / "states.npz", **{k: np.asarray(v) for k, v in all_states.items()}
    )
    # Stream real simulation frames to ffmpeg; PNGs above are lossless comparison evidence.
    import subprocess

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
            f"{frames[0].shape[1]}x{frames[0].shape[0]}",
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
            str(args.output / "three_cameras.mp4"),
        ],
        stdin=subprocess.PIPE,
    )
    for f in frames:
        proc.stdin.write(f.tobytes())
    proc.stdin.close()
    assert proc.wait() == 0
    metrics["joint_motion_max_rad"] = max(
        float(np.abs(np.asarray(all_states[k]) - initial[k]).max())
        for k in initial
        if k.endswith("/joints")
    )
    if args.repeat_reset and adapter:
        obs = adapter.reset(entry, args.seed)
        again = native_state()
        metrics["repeat_reset_max_state_error"] = {
            k: float(np.abs(again[k] - initial[k]).max()) for k in initial
        }
        metrics["repeat_reset_camera_count"] = len(env.capture_manager.tiled_cameras)
        Image.fromarray(adapter.frame()).save(args.output / "repeat_reset_head.png")
        assert len(env.capture_manager.tiled_cameras) == len(cameras)
        assert not adapter.check_success(entry)["success"]
    if adapter:
        still_before = native_state()
        noop = adapter.noop_action()
        for _ in range(10):
            adapter.step(noop)
        still_after = native_state()
        metrics["noop_joint_drift_rad"] = max(
            float(np.abs(still_after[k] - still_before[k]).max())
            for k in still_before
            if k.endswith("/joints")
        )
        assert metrics["noop_joint_drift_rad"] < 1e-3
        assert not adapter.check_success(entry)["success"]
    if adapter and args.task == "stack_bowls":
        # Predicate fixtures, not robot-solved episodes. Reset the reward latch per case.
        lm = env.scene_manager.layout_manager
        base = initial["bowl0"][:3].copy()
        original_poses = {label: initial[label].copy() for label in ("bowl0", "bowl1", "bowl2")}
        fixtures = []
        for case, expected in [
            ("separated", False),
            ("aligned_stack", True),
            ("offset_middle", False),
            ("upside_down_top", False),
        ]:
            for i, label in enumerate(("bowl0", "bowl1", "bowl2")):
                obj = lm.get_scene_object(0, lm.get_instance_name(env_idx=0, label=label))
                pos = base + np.array([0, 0, 0.02 * i])
                quat = np.array([1.0, 0, 0, 0])
                if case == "separated":
                    pos = original_poses[label][:3]
                if case == "offset_middle" and i == 1:
                    pos = pos + np.array([0.12, 0, 0])
                if case == "upside_down_top" and i == 2:
                    quat = np.array([0.0, 1, 0, 0])
                obj.set_world_pose(position=pos, orientation=quat)
                obj._apply_default_velocities()
            env.reward_manager.reset()
            env.reward_manager.init_state()
            env.run_reward()
            env.reward_manager.step()
            result = adapter.check_success(entry)
            native_success = bool(env.reward_manager.get_reward()[0] > 0.999)
            assert result["success"] == native_success == expected, (case, result)
            fixtures.append(
                {"case": case, "expected": expected, "native": native_success, "adapter": result}
            )
            adapter._observe()
            Image.fromarray(adapter.frame()).save(args.output / f"predicate_{case}.png")
        metrics["predicate_fixtures"] = fixtures
    if args.switch_task:
        assert adapter is not None, "--switch-task requires --mode adapter"
        switches = []
        for task_name in (args.switch_task, args.task):
            switched = entry.model_copy(update={"task": task_name, "base_task": task_name})
            adapter.reset(switched, args.seed)
            env = adapter.env
            snapshot = adapter.privileged_state()
            assert snapshot.t == 0
            assert env.task_name == task_name
            assert len(env.capture_manager.tiled_cameras) == len(adapter.capabilities.cameras)
            assert not adapter.check_success(switched)["success"]
            adapter.step(adapter.noop_action())
            assert adapter.privileged_state().t == 1
            switches.append(
                {
                    "task": task_name,
                    "object_labels": list(snapshot.object_pose),
                    "cameras": adapter.capabilities.cameras,
                    "noop_step": True,
                }
            )
            Image.fromarray(adapter.frame()).save(args.output / f"switch_{task_name}.png")
        metrics["task_switches"] = switches
    (args.output / "result.json").write_text(json.dumps(metrics, indent=2))
    print("VALIDATION_RESULT", json.dumps(metrics), flush=True)
except BaseException:
    import traceback

    failure = traceback.format_exc()
    (args.output / "failure.txt").write_text(failure)
    print(failure, flush=True)
finally:
    faulthandler.cancel_dump_traceback_later()
    if adapter is not None:
        env = adapter.env
    if env is not None:
        env.sim.sim._disable_app_control_on_stop_handle = True
        env.close()
    if failure is not None:
        # app.close() may exit the process; keep a failing exit code on exceptions.
        import atexit
        import os

        atexit.register(lambda: os._exit(1))
    app.close()
