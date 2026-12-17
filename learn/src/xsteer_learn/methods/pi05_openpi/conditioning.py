"""One preprocessing contract for training and serving stateful pi05."""

import io

import numpy as np
from PIL import Image

CAMERA_KEYS = ("rgb", "left_wrist", "right_wrist")
MODEL_KEYS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
CANVAS_KEY = "canvas_0_rgb"


def resize_rgb(value):
    from openpi_client.image_tools import resize_with_pad

    if isinstance(value, (bytes, bytearray)):
        value = np.asarray(Image.open(io.BytesIO(value)).convert("RGB"))
    value = np.asarray(value)
    if value.ndim != 3 or value.shape[-1] != 3 or value.dtype != np.uint8:
        raise ValueError("Expected uint8 RGB image")
    return resize_with_pad(value, 224, 224)


class Preprocessor:
    def __init__(self, spec, stats):
        from openpi import transforms
        from openpi.models.tokenizer import PaligemmaTokenizer

        if not spec["pi05"] or not spec["discrete_state_input"]:
            raise ValueError("V2 requires stateful pi05")
        self.spec = spec
        self.encoder = PaligemmaTokenizer(spec["max_token_len"] + 1)
        self.state_normalize = transforms.Normalize(
            {"state": stats["state"]}, use_quantiles=True, strict=True
        )
        self.action_normalize = transforms.Normalize(
            {"actions": stats["actions"]}, use_quantiles=True, strict=True
        )
        self.action_unnormalize = transforms.Unnormalize(
            {"actions": stats["actions"]}, use_quantiles=True
        )

    def tokens(self, prompt, normalized_state):
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Condition text must be nonempty")
        state = np.asarray(normalized_state)
        if state.shape != (self.spec["state_dim"],) or not np.isfinite(state).all():
            raise ValueError("Invalid normalized state")
        ids, mask = self.encoder.tokenize(prompt, state)
        n = self.spec["max_token_len"]
        if int(mask.sum()) > n:
            raise ValueError("Task plus state exceeds token budget; refusing silent truncation")
        return ids[:n].astype(np.int32), mask[:n].astype(bool)

    def observation(self, batch):
        from openpi.models.model import Observation

        state = np.asarray(batch["state"], np.float32)
        if (
            state.ndim != 2
            or state.shape[1] != self.spec["state_dim"]
            or not np.isfinite(state).all()
        ):
            raise ValueError("State shape/values disagree with contract")
        normalized = self.state_normalize({"state": state})["state"].astype(np.float32)
        tokens = [self.tokens(p, s) for p, s in zip(batch["prompt"], normalized, strict=True)]
        count = len(state)
        images = {}
        masks = {}
        for key, source in zip(MODEL_KEYS, CAMERA_KEYS, strict=True):
            valid = source in batch
            images[key] = (
                np.stack([resize_rgb(v) for v in batch[source]]).astype(np.float32) / 127.5 - 1
                if valid
                else np.zeros((count, 224, 224, 3), np.float32)
            )
            masks[key] = np.full(count, valid, dtype=bool)
        if self.spec["condition"] == "task_canvas":
            if "canvas" not in batch:
                raise ValueError("Missing stage-start canvas")
            images[CANVAS_KEY] = (
                np.stack([resize_rgb(v) for v in batch["canvas"]]).astype(np.float32) / 127.5 - 1
            )
            masks[CANVAS_KEY] = np.ones(count, bool)
        return Observation(
            images=images,
            image_masks=masks,
            state=np.pad(normalized, ((0, 0), (0, 32 - state.shape[1]))),
            tokenized_prompt=np.stack([v[0] for v in tokens]),
            tokenized_prompt_mask=np.stack([v[1] for v in tokens]),
        )

    def training_pair(self, batch):
        actions = np.asarray(batch["actions"], np.float32)
        if actions.shape[1:] != (self.spec["action_horizon"], self.spec["native_action_dim"]):
            raise ValueError("Action shape disagrees with contract")
        normalized = self.action_normalize({"actions": actions})["actions"].astype(np.float32)
        return self.observation(batch), np.pad(
            normalized, ((0, 0), (0, 0), (0, 32 - actions.shape[-1]))
        )


def inference_state(platform, state):
    if platform not in ("robotwin", "robodojo", "libero", "robocasa365", "robocasa_gr1"):
        # Real robots: the native dataset state vector, in dataset column order.
        from .configuration import REAL_ROBOTS

        vector = np.asarray(state["vector"], np.float32)
        robot = REAL_ROBOTS[platform]
        if "state_columns" in robot and len(vector) == robot["native_state_dim"]:
            vector = vector[robot["state_columns"]]
        return vector
    if platform in ("robotwin", "robodojo"):
        return np.concatenate(
            [
                state[k]
                for k in ("left_joint_pos", "left_gripper", "right_joint_pos", "right_gripper")
            ]
        ).astype(np.float32)
    if platform == "libero":
        pose = np.asarray(state["ee_pose"])
        q = pose[[4, 5, 6, 3]].astype(float)
        q /= np.linalg.norm(q)
        # Preserve quaternion sign. LIBERO demonstrations use quat2axisangle's
        # [0, 2*pi] branch, including rotation vectors with norm > pi.
        size = np.linalg.norm(q[:3])
        rot = 2 * q[:3] if size < 1e-10 else q[:3] * (2 * np.arctan2(size, q[3]) / size)
        return np.r_[pose[:3], rot, state["gripper_qpos"]].astype(np.float32)
    if platform == "robocasa365":
        base, ee = np.asarray(state["base_pose"]), np.asarray(state["ee_pose"])
        return np.r_[
            base[:3], base[[4, 5, 6, 3]], ee[:3], ee[[4, 5, 6, 3]], state["gripper_qpos"]
        ].astype(np.float32)
    if platform == "robocasa_gr1":
        return np.concatenate(
            [state[k] for k in ("left_joint_pos", "right_joint_pos", "waist_joint_pos")]
        ).astype(np.float32)
    raise ValueError(platform)
