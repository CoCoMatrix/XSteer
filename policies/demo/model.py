"""Reference policy adapter: holds every arm at its current joint position.

Copy this directory to policies/<YOUR_POLICY>/ and replace act(). Everything a model sees
and must return is defined in xsteer/interface/policy_eval.py; never read the simulator.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from xsteer.interface.policy_eval import PolicyModel


class Model(PolicyModel):
    # A steerable S1 declares what it reads, for example:
    #   capabilities = S1Capabilities(accepts={"text", "canvas"})
    # The default is task-level text only (obs["instruction"]).

    def __init__(self, config: dict[str, Any]):
        super().__init__(config)
        # Load checkpoints here, before the server opens its port.
        self.chunk_size = int(config.get("chunk_size", 8))

    def reset(self, seed: int | None = None) -> None:
        pass  # reseed here if the policy samples

    def act(self, obs: dict[str, Any]) -> list[dict[str, Any]]:
        # obs["images"][camera] is H×W×3 uint8 RGB; obs["state"] holds <arm>_joint_pos,
        # <arm>_gripper (and <arm>_ee_pose where the platform has it); obs["steer"] is
        # the latest S2 command or None.
        action = {
            key: np.asarray(value)
            for key, value in obs["state"].items()
            if key.endswith(("joint_pos", "gripper"))
        }
        return [action] * self.chunk_size
