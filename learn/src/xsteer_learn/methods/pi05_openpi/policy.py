"""Stateful v2 policy adapter; deliberately separate from running legacy evaluators."""

import json
from pathlib import Path

import numpy as np

from .conditioning import Preprocessor, inference_state
from .configuration import REAL_ROBOTS, architecture

OSC_SCALE = np.array([0.05, 0.05, 0.05, 0.5, 0.5, 0.5])
# Piper gripper opening width in metres (training data spans about 0 to 0.07).
PIPER_GRIPPER_MAX_M = 0.08

RENAMED_PLATFORMS = {"libero_plus": "libero"}


def action_commands(platform, chunk, state):
    chunk = np.asarray(chunk).copy()
    if not np.isfinite(chunk).all():
        raise ValueError("Nonfinite policy prediction")
    if platform in REAL_ROBOTS:
        cols = REAL_ROBOTS[platform]["delta_joints"]
        chunk[:, cols] += state[cols]
        if platform == "piper":
            chunk[:, [6, 13]] = np.clip(chunk[:, [6, 13]], 0.0, PIPER_GRIPPER_MAX_M)
        # Absolute native action vector, in the dataset's action column order.
        return [dict(vector=r) for r in chunk]
    if platform in ("robodojo", "robotwin"):
        joints = [*range(6), *range(7, 13)]
        chunk[:, joints] += state[joints]
        return [
            dict(
                left_joint_pos=r[:6],
                left_gripper=np.clip(r[6:7], 0, 1),
                right_joint_pos=r[7:13],
                right_gripper=np.clip(r[13:14], 0, 1),
            )
            for r in chunk
        ]
    if platform == "libero":
        return [
            dict(
                delta_pose=np.clip(r[:6], -1, 1) * OSC_SCALE,
                gripper=(1 - np.clip(r[6:7], -1, 1)) / 2,
            )
            for r in chunk
        ]
    if platform == "robocasa365":
        return [
            dict(
                delta_pose=np.clip(r[5:11], -1, 1) * OSC_SCALE,
                gripper=(1 - np.clip(r[11:12], -1, 1)) / 2,
                base_motion=np.clip(r[:4], -1, 1),
                base_mode=np.array([float(r[4] >= 0)]),
            )
            for r in chunk
        ]
    if platform == "robocasa_gr1":
        return [
            dict(
                left_joint_pos=r[:7],
                left_gripper=np.clip(r[7:13], -3, 3),
                right_joint_pos=r[13:20],
                right_gripper=np.clip(r[20:26], -3, 3),
            )
            for r in chunk
        ]
    raise ValueError(platform)


class StatefulPolicy:
    def __init__(self, checkpoint, replan_steps=5):
        import flax.nnx as nnx
        import jax
        from openpi.shared import normalize

        from .orbax_compat import restore_params_compat

        checkpoint = Path(checkpoint)
        if not (checkpoint / "_CHECKPOINT_METADATA").is_file() or not json.loads(
            (checkpoint / "_CHECKPOINT_METADATA").read_text()
        ).get("commit_timestamp_nsecs"):
            raise ValueError("Checkpoint not finalized")
        contract = json.loads((checkpoint.parent / "training_contract.json").read_text())
        self.spec = contract["recipe"]
        if (
            self.spec["schema"] != "xsteer-stateful-pi05-v2"
            or not self.spec["discrete_state_input"]
        ):
            raise ValueError("Requires stateful v2 checkpoint")
        # Checkpoints trained before LIBERO-Plus was renamed LIBERO keep the old name for their
        # normalization assets.
        asset_id = self.spec["platform"]
        self.spec = {**self.spec, "platform": RENAMED_PLATFORMS.get(asset_id, asset_id)}
        self.platform = self.spec["platform"]
        self.replan_steps = replan_steps
        if not 1 <= replan_steps <= self.spec["action_horizon"]:
            raise ValueError("Invalid executed chunk length")
        expected = contract["data"]["norm_sha256"]
        import hashlib

        if (
            hashlib.sha256(
                (checkpoint / "assets" / asset_id / "norm_stats.json").read_bytes()
            ).hexdigest()
            != expected
        ):
            raise ValueError("Checkpoint normalization differs from training contract")
        self.pre = Preprocessor(self.spec, normalize.load(checkpoint / "assets" / asset_id))
        self.network = architecture(self.spec).load(
            restore_params_compat(checkpoint / "params", dtype=jax.numpy.bfloat16)
        )
        self.infer = nnx.jit(lambda net, rng, obs: net.sample_actions(rng, obs))
        self.reset()

    def reset(self, seed=None):
        import jax

        self.rng = jax.random.key(0 if seed is None else seed)

    def batch_from_observation(self, obs):
        if obs["platform"] != self.platform:
            raise ValueError("Platform differs from checkpoint")
        steer = obs["steer"]
        text = steer["text"]
        expected = self.spec["text_level"]
        if text["level"] != expected:
            raise ValueError(f"Requires {expected} text")
        batch = dict(
            state=inference_state(self.platform, obs["state"])[None], prompt=[text["content"]]
        )
        camera_names = {
            "robodojo": ("head", None, None),
            "robotwin": ("head", "left_wrist", "right_wrist"),
            "libero": ("front", "wrist", None),
            "robocasa365": ("left", "wrist", "right"),
            "robocasa_gr1": ("head", None, None),
            **{k: ("head", "left_wrist", "right_wrist") for k in REAL_ROBOTS},
        }[self.platform]
        for key, name in zip(("rgb", "left_wrist", "right_wrist"), camera_names, strict=True):
            if name:
                batch[key] = [obs["images"][name]]
        if self.spec["condition"] == "task_canvas":
            batch["canvas"] = [steer["canvas"]["image_jpeg"]]
        return batch

    def act(self, obs):
        import jax

        batch = self.batch_from_observation(obs)
        data = self.pre.observation(batch)
        self.rng, rng = jax.random.split(self.rng)
        predicted = np.asarray(self.infer(self.network, rng, data))[
            0, :, : self.spec["native_action_dim"]
        ]
        chunk = self.pre.action_unnormalize({"actions": predicted})["actions"][: self.replan_steps]
        return action_commands(self.platform, chunk, batch["state"][0])
