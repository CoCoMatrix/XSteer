"""VPP2 (RoboDojo EE16) behind the xsteer policy interface.

Mirrors the upstream RoboDojo client: every executed step's observation reaches the model
once (history of 8 frames, stride 25), one inference per 24 executed steps, and the
16-value action [left ee pose, left gripper, right ee pose, right gripper] goes to the
native IK unchanged (RoboDojo `ee` control mode).
"""

from __future__ import annotations

import sys
from contextlib import nullcontext as _nullcontext
from typing import Any

import numpy as np
from xsteer.interface.policy_eval import PolicyModel

ARMS = ("left", "right")


class Model(PolicyModel):
    action_type = "ee"
    observe_every_step = True

    def __init__(self, config: dict[str, Any]):
        super().__init__(config)
        if config.get("vpp2_src") and config["vpp2_src"] not in sys.path:
            sys.path.insert(0, config["vpp2_src"])
        import torch
        from vpp2.policy import get_model

        # Build modules directly on the GPU: the 14B video DiT is constructed in fp32 before
        # its bf16 weights load, ~56 GB, more than the 62 GB of host RAM on our servers.
        # Placement only; the loaded weights and dtypes are the same as upstream.
        device = config.get("device") or "cuda"
        with torch.device(device) if config.get("construct_on_device", True) else _nullcontext():
            self.model = get_model(config)
        self.replan_steps = int(self.model.replan_steps)
        self.default_instruction = str(config.get("default_instruction") or "")
        self._encoded = None

    def reset(self) -> None:
        self.model.reset()
        self._encoded = None

    @staticmethod
    def _encode(obs: dict[str, Any]) -> dict[str, Any]:
        images, state = obs["images"], obs["state"]
        vector = np.concatenate(
            [np.r_[state[f"{arm}_ee_pose"], state[f"{arm}_gripper"]] for arm in ARMS]
        ).astype(np.float32)
        return {
            "env_idx": 0,
            "observation": {
                "head_camera": {"rgb": images["head"]},
                "left_camera": {"rgb": images["left_wrist"]},
                "right_camera": {"rgb": images["right_wrist"]},
            },
            "joint_action": {"vector": vector},
        }

    def observe(self, obs: dict[str, Any]) -> None:
        self._encoded = self._encode(obs)
        self.model.observe(self._encoded)

    def act(self, obs: dict[str, Any]) -> list[dict[str, Any]]:
        self.observe(obs)
        instruction = obs.get("instruction") or self.default_instruction
        chunk = np.asarray(
            self.model._infer_action_chunk(self._encoded, instruction), dtype=np.float64
        )[: self.replan_steps]
        # The native controller clips openings to [0, 1]; the interface requires it.
        return [
            {
                "left_ee_pose": a[0:7],
                "left_gripper": np.clip(a[7:8], 0, 1),
                "right_ee_pose": a[8:15],
                "right_gripper": np.clip(a[15:16], 0, 1),
            }
            for a in chunk
        ]
