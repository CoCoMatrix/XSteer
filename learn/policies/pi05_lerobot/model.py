"""pi0.5 in LeRobot format for LIBERO, RoboTwin and RoboCasa365 training conventions.

Each codec turns a standard observation into the checkpoint's image keys and state vector,
and its raw action vector into a standard action.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from xsteer.interface.policy_eval import PolicyModel

OSC_SCALE = np.array([0.05, 0.05, 0.05, 0.5, 0.5, 0.5])  # robosuite OSC_POSE output_max


def xyzw(quat: np.ndarray) -> np.ndarray:
    return np.asarray(quat)[[1, 2, 3, 0]]


def axis_angle(quat: np.ndarray) -> np.ndarray:
    """robosuite quat2axisangle of a wxyz quaternion."""
    w, v = float(np.clip(quat[0], -1, 1)), np.asarray(quat[1:])
    den = np.sqrt(1 - w * w)
    return np.zeros(3) if np.isclose(den, 0) else v * 2 * np.arccos(w) / den


def opening(close: float) -> np.ndarray:
    """Gripper opening of a command that is -1 open, +1 close."""
    return np.array([(1 - np.clip(close, -1, 1)) / 2])


class Libero:
    action_type = "delta_ee"

    @staticmethod
    def observation(obs):
        # The training images are rotated by 180 degrees in the raw buffer; ours are
        # upright, so they differ by a horizontal flip.
        images = {
            "image": obs["images"]["front"][:, ::-1],
            "image2": obs["images"]["wrist"][:, ::-1],
        }
        s = obs["state"]
        pose = s["ee_pose"]
        return images, np.r_[pose[:3], axis_angle(pose[3:]), s["gripper_qpos"]]

    @staticmethod
    def action(a):
        return {"delta_pose": np.clip(a[:6], -1, 1) * OSC_SCALE, "gripper": opening(a[6])}


class RoboTwin:
    action_type = "joint"

    @staticmethod
    def observation(obs):
        images = {
            "cam_high": obs["images"]["head"],
            "cam_left_wrist": obs["images"]["left_wrist"],
            "cam_right_wrist": obs["images"]["right_wrist"],
        }
        s = obs["state"]
        keys = ("left_joint_pos", "left_gripper", "right_joint_pos", "right_gripper")
        return images, np.concatenate([s[key] for key in keys])

    @staticmethod
    def action(a):
        return {
            "left_joint_pos": a[0:6],
            "left_gripper": np.clip(a[6:7], 0, 1),
            "right_joint_pos": a[7:13],
            "right_gripper": np.clip(a[13:14], 0, 1),
        }


class RoboCasa365:
    """Raw robosuite order (arm, gripper, base, mode), as lerobot/pi05_robocasa was trained.

    The official RoboCasa365 LeRobot datasets put the base first; the checkpoint's own
    normalizer statistics tell the two apart (torso std 0 at index 10, base position at 7-9).
    """

    action_type = "delta_ee"

    @staticmethod
    def observation(obs):
        images = {
            "robot0_agentview_left": obs["images"]["left"],
            "robot0_eye_in_hand": obs["images"]["wrist"],
            "robot0_agentview_right": obs["images"]["right"],
        }
        s = obs["state"]
        base, ee = s["base_pose"], s["ee_pose"]
        state = np.r_[ee[:3], xyzw(ee[3:]), base[:3], xyzw(base[3:]), s["gripper_qpos"]]
        return images, state

    @staticmethod
    def action(a):
        return {
            "delta_pose": np.clip(a[0:6], -1, 1) * OSC_SCALE,
            "gripper": np.array([0.0 if a[6] > 0 else 1.0]),
            "base_motion": np.clip(a[7:11], -1, 1),
            "base_mode": np.array([1.0 if a[11] > 0 else 0.0]),
        }


class GR1Untrained:
    """Exercise the GR1 environment with LIBERO weights, which never saw this robot.

    Small joint offsets from a meaningless prediction: for checking that the environment
    resets, steps, renders and judges. Not a policy result.
    """

    action_type = "joint"

    @staticmethod
    def observation(obs):
        head = obs["images"]["head"]
        return {"image": head, "image2": head}, np.r_[obs["state"]["right_joint_pos"], 0.0]

    @staticmethod
    def actions(chunk, obs):
        s = obs["state"]
        offset = np.zeros(7)
        result = []
        for a in chunk:
            offset = np.clip(offset + 0.03 * np.clip(a[:7], -1, 1), -0.3, 0.3)
            hand = np.full(6, np.clip(a[6], -1, 1))
            result.append(
                {
                    "right_joint_pos": s["right_joint_pos"] + offset,
                    "right_gripper": hand,
                    "left_joint_pos": s["left_joint_pos"] + offset * 0.5,
                    "left_gripper": hand,
                }
            )
        return result


CODECS = {
    "libero": Libero,
    "robotwin": RoboTwin,
    "robocasa365": RoboCasa365,
    "gr1_untrained": GR1Untrained,
}


class Model(PolicyModel):
    def __init__(self, config: dict[str, Any]):
        super().__init__(config)
        self.history = None
        if config.get("history_root"):
            from policies.native_history import ModelHistory

            self.history = ModelHistory(config["history_root"])
        self.codec = CODECS[config["robot"]]
        self.action_type = self.codec.action_type
        self.replan_steps = int(config.get("replan_steps", 10))

        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.pi05 import PI05Policy

        self.torch = torch
        path = config["checkpoint_path"]
        policy_config = PreTrainedConfig.from_pretrained(path)
        policy_config.device = config.get("device", "cuda")
        policy_config.compile_model = False
        policy_config.gradient_checkpointing = False
        self.policy = PI05Policy.from_pretrained(path, config=policy_config)
        self.policy.eval().to(policy_config.device)
        if self.history:
            preprocess = self.policy._preprocess_images

            def logged_images(batch):
                views, masks = preprocess(batch)
                self.model_inputs = {
                    f"encoder_view_{i}": view.detach().cpu().float().numpy()
                    for i, view in enumerate(views)
                }
                for name in ("observation.language.tokens", "observation.language.attention_mask"):
                    self.model_inputs[name] = batch[name].detach().cpu().numpy()
                return views, masks

            self.policy._preprocess_images = logged_images
        self.pre, self.post = make_pre_post_processors(
            policy_config,
            pretrained_path=path,
            preprocessor_overrides={
                "device_processor": {"device": policy_config.device},
                "tokenizer_processor": {"tokenizer_name": config["tokenizer_path"]},
            },
        )

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self.torch.manual_seed(seed)
        self.policy.reset()
        if self.history:
            self.history.reset(seed)

    def act(self, obs: dict[str, Any]) -> list[dict[str, Any]]:
        torch = self.torch
        images, state = self.codec.observation(obs)
        batch: dict[str, Any] = {
            f"observation.images.{key}": torch.from_numpy(
                np.ascontiguousarray(image).transpose(2, 0, 1)
            ).float()
            / 255.0
            for key, image in images.items()
        }
        batch["observation.state"] = torch.from_numpy(np.asarray(state, dtype=np.float32))
        batch["task"] = obs["instruction"] or ""
        with torch.inference_mode():
            chunk = self.policy.predict_action_chunk(self.pre(batch))
            chunk = self.post(chunk)
        chunk = chunk[0].float().cpu().numpy().astype(np.float64)
        if self.history:
            self.history.write(obs, images, state, chunk=chunk, model_inputs=self.model_inputs)
        chunk = chunk[: self.replan_steps]
        if hasattr(self.codec, "actions"):
            return self.codec.actions(chunk, obs)
        return [self.codec.action(a) for a in chunk]
