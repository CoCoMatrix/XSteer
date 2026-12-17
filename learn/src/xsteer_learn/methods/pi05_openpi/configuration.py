"""Portable, explicit recipes for the ten state-conditioned OpenPI experiments."""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path

SIM_PLATFORMS = ("robodojo", "robotwin", "libero", "robocasa365", "robocasa_gr1")
# Real robots: one model per annotated task; the task is chosen by the prepared root.
# delta_joints: action columns that are absolute joint targets and become deltas to
# the same-index state column at sampling time; all other columns stay absolute.
# Optional: native_state_dim / native_action_dim with state_columns / action_columns to
# train on a subset of the recorded vector (the model never commands the other columns).
# examples/real_robot/README.md walks through adding a robot.
REAL_ROBOTS = {
    "piper": dict(
        robot_type="piper_leader_follower",
        state_dim=14,
        action_dim=14,
        delta_joints=[*range(6), *range(7, 13)],
        cameras=dict(
            rgb="observation.images.camera_head",
            left_wrist="observation.images.camera_left",
            right_wrist="observation.images.camera_right",
        ),
    ),
}
REAL_PLATFORMS = tuple(REAL_ROBOTS)
PLATFORMS = SIM_PLATFORMS + REAL_PLATFORMS
CONDITIONS = ("subtask", "task_canvas", "task")
TASK_TEXT_CONDITIONS = ("task_canvas", "task")
OPENPI_COMMIT = "215abfb217dbac7d5f1273282331b9b1866c0479"
DEFAULT_SAVE_EVERY = 6000
ROOT = Path(__file__).resolve().parent


def recipe(platform, condition):
    if platform not in PLATFORMS or condition not in CONDITIONS:
        raise ValueError("Unknown platform or input condition")
    libero = platform == "libero"
    work = Path(os.environ.get("PI05_WORK_ROOT", "runs/pi05")).expanduser().resolve()
    prepared = Path(os.environ.get("PI05_PREPARED_ROOT", work / "prepared")).expanduser().resolve()
    return dict(
        schema="xsteer-stateful-pi05-v2",
        platform=platform,
        condition=condition,
        reference_recipe="openpi/pi05_libero + explicit state input"
        if libero
        else "openpi/standard pi05 fine-tuning defaults",
        openpi_commit=OPENPI_COMMIT,
        pi05=True,
        discrete_state_input=True,
        max_token_len=200,
        action_dim=32,
        action_horizon=10 if libero else 50,
        dtype="bfloat16",
        steps=30000,
        global_batch=64,
        fsdp_devices=8,
        seed=42,
        save_every=DEFAULT_SAVE_EVERY,
        optimizer=dict(b1=0.9, b2=0.95, eps=1e-8, weight_decay=1e-10, clip_gradient_norm=1.0),
        learning_rate=dict(
            warmup_steps=10000 if libero else 1000,
            peak_lr=5e-5 if libero else 2.5e-5,
            decay_steps=1000000 if libero else 30000,
            decay_lr=5e-5 if libero else 2.5e-6,
        ),
        ema_decay=0.999 if libero else 0.99,
        freeze="none",
        state_schema={
            "libero": "eef_position_axis_angle_gripper8",
            "robocasa_gr1": "left_arm7_right_arm7_waist3",
        }.get(platform, "native_dataset_state"),
        state_dim={
            "robodojo": 14,
            "robotwin": 14,
            "libero": 8,
            "robocasa365": 16,
            "robocasa_gr1": 17,
            **{k: v["state_dim"] for k, v in REAL_ROBOTS.items()},
        }[platform],
        native_action_dim={
            "robodojo": 14,
            "robotwin": 14,
            "libero": 7,
            "robocasa365": 12,
            "robocasa_gr1": 26,
            **{k: v["action_dim"] for k, v in REAL_ROBOTS.items()},
        }[platform],
        action_convention="joint_delta_except_grippers"
        if platform in ("robodojo", "robotwin", *REAL_PLATFORMS)
        else (
            "absolute_arms_and_hand_targets_no_waist"
            if platform == "robocasa_gr1"
            else "native_delta_ee"
        ),
        delta_joints=REAL_ROBOTS[platform]["delta_joints"] if platform in REAL_ROBOTS else None,
        image_resize="openpi_resize_with_pad_upscale_and_downscale",
        text_level="task" if condition in TASK_TEXT_CONDITIONS else "subtask",
        canvas="immutable_stage_start_overlay" if condition == "task_canvas" else None,
        temporal_padding="repeat_stage_last_action",
        sampler="rotated_shuffled_locality_pools",
        sampler_block_frames=64,
        sampler_active_blocks=64,
        data_root=str(prepared / platform),
        checkpoint_root=str(
            Path(os.environ.get("PI05_CHECKPOINT_ROOT", work / "checkpoints"))
            .expanduser()
            .resolve()
        ),
        cache_root=str(work / "cache"),
        base_params=os.environ.get("PI05_BASE_PARAMS", ""),
        rtc_max_delay=0,
    )


def architecture(spec):
    from openpi.models.pi0_config import Pi0Config

    cfg = Pi0Config(
        pi05=True,
        discrete_state_input=True,
        action_horizon=spec["action_horizon"],
        max_token_len=spec["max_token_len"],
    )
    if spec["condition"] == "task_canvas":
        from .canvas_model import install_canvas_model

        cfg = install_canvas_model()(
            **{f.name: getattr(cfg, f.name) for f in dataclasses.fields(cfg)}
        )
    if spec.get("rtc_max_delay"):
        from .rtc_model import install_training_time_rtc

        install_training_time_rtc(spec["rtc_max_delay"])
    return cfg


def train_config(spec, run, devices=8, batch=None, steps=None, resume=False, save_every=None):
    from openpi import transforms
    from openpi.training import config, optimizer, weight_loaders

    interval = spec.get("save_every", DEFAULT_SAVE_EVERY) if save_every is None else save_every
    if interval < 1:
        raise ValueError("save_every must be positive")
    return config.TrainConfig(
        name="xsteer_v2_" + spec["platform"] + "_" + spec["condition"],
        exp_name=run,
        model=architecture(spec),
        data=config.SimpleDataConfig(
            repo_id="xsteer-pfs/" + spec["platform"],
            assets=config.AssetsConfig(
                assets_dir=str(Path(spec["data_root"]).parent), asset_id=spec["platform"]
            ),
            data_transforms=lambda _: transforms.Group(),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(spec["base_params"]),
        batch_size=batch or spec["global_batch"],
        fsdp_devices=devices,
        num_train_steps=steps or spec["steps"],
        seed=spec["seed"],
        lr_schedule=optimizer.CosineDecaySchedule(**spec["learning_rate"]),
        optimizer=optimizer.AdamW(**spec["optimizer"]),
        ema_decay=spec["ema_decay"],
        checkpoint_base_dir=spec["checkpoint_root"],
        save_interval=interval,
        keep_period=None,
        log_interval=20,
        wandb_enabled=False,
        resume=resume,
        overwrite=False,
        policy_metadata={
            "training_contract": "training_contract.json",
            "state_conditioning": "normalized_discrete_prefix",
        },
    )
