"""Bridge to the unified benchmark API, kept separate from light training imports."""

from __future__ import annotations

from xsteer.interface.policy_eval import PolicyModel
from xsteer.schema.command import S1Capabilities

from .policy import StatefulPolicy


class Model(PolicyModel):
    def __init__(self, options):
        super().__init__(options)
        if not options.get("checkpoint"):
            raise ValueError("Set checkpoint to a numbered v2 checkpoint directory")
        self.policy = StatefulPolicy(options["checkpoint"], options.get("replan_steps", 5))
        canvas = self.policy.spec["condition"] == "task_canvas"
        self.capabilities = S1Capabilities(
            accepts={"text", "canvas"} if canvas else {"text"},
            text_levels={self.policy.spec["text_level"]},
        )
        self.action_type = (
            "joint" if self.policy.platform in ("robodojo", "robotwin") else "delta_ee"
        )

    @property
    def rng(self):
        return self.policy.rng

    @rng.setter
    def rng(self, value):
        self.policy.rng = value

    def reset(self, seed=None):
        return self.policy.reset(seed)

    def act(self, obs):
        return self.policy.act(obs)
