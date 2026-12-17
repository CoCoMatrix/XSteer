"""A tiny simulator-free platform for tests: a block on a line must reach a target side.

The entry's task_kwargs name the target ("left" or "right"); the instruction says it. An
Iterate entry hides which side works (hidden_side) so only trying reveals it.
"""

from __future__ import annotations

import numpy as np
from xsteer.platform import Capabilities, PlatformAdapter, PrivilegedState
from xsteer.schema.command import S1Capabilities, SteerCommand, TextLevel, TextSlot
from xsteer.schema.suite import IterateConfig, PlanStep, Split, SuiteEntry, Track


def entry(target: str, *, track=Track.INSTRUCT, split=Split.SPATIAL, hidden=None) -> SuiteEntry:
    return SuiteEntry(
        entry_id=f"push-{target}" + (f"-{hidden}" if hidden else ""),
        platform="fake",
        track=track,
        split=split,
        base_task="push",
        task="push",
        task_kwargs={"target": target, "hidden_side": hidden},
        factor="side" if track is Track.INSTRUCT else None,
        seeds=[0, 1],
        instruction=f"push the block to the {target}",
        counterfactual_group="push" if track is Track.INSTRUCT else None,
        reference_plan=[PlanStep(subtask=f"push {target}", predicate="at_target")],
        iterate=IterateConfig(max_attempts=3) if track is Track.ITERATE else None,
    )


class LineAdapter(PlatformAdapter):
    name = "fake"
    capabilities = Capabilities(object_gt="gt", has_expert=False, arms=["main"], cameras=["main"])

    def reset(self, entry: SuiteEntry, seed: int) -> dict:
        self.x, self.entry = 0, entry
        return {"x": self.x, "instruction": entry.instruction}

    def step(self, action: np.ndarray) -> dict:
        self.x += int(np.sign(action[0]))
        return {"x": self.x}

    def noop_action(self) -> np.ndarray:
        return np.zeros(1)

    def frame(self) -> np.ndarray:
        return np.full((2, 2, 3), self.x % 255, dtype=np.uint8)

    def privileged_state(self) -> PrivilegedState:
        return PrivilegedState(t=0, ee_pose={}, gripper={}, cameras={}, extras={"x": self.x})

    def check_success(self, entry: SuiteEntry) -> dict:
        side = entry.task_kwargs["hidden_side"] or entry.task_kwargs["target"]
        return {"success": self.x == (-3 if side == "left" else 3), "rubric": {}}


class SideExecutor:
    """Pushes toward the side named in the latest text command; `habit` ignores the text."""

    capabilities = S1Capabilities(accepts={"text"})

    def __init__(self, habit: str | None = None) -> None:
        self.habit = habit

    def reset(self) -> None:
        pass

    def act(self, obs: dict, command: SteerCommand | None) -> np.ndarray:
        side = self.habit or ("left" if "left" in command.text.content else "right")
        return np.array([[-1.0 if side == "left" else 1.0]] * 3)


class TryOtherSideBrain:
    """Iterate brain: tries the instructed side first, then the side not yet tried, if the
    record says what was tried. Without a record it repeats its first choice."""

    def reset(self, task_context: dict) -> None:
        self.side = "left" if "left" in task_context["instruction"] else "right"
        record = task_context.get("record")
        tried = {
            c["text"]["content"] for attempt in record or [] for c in attempt.get("commands", [])
        }
        if f"push {self.side}" in tried:
            self.side = "right" if self.side == "left" else "left"

    def plan(self, obs: dict, history: list[SteerCommand]) -> SteerCommand:
        return SteerCommand(
            t=0,
            trigger="start",
            text=TextSlot(level=TextLevel.SUBTASK, content=f"push {self.side}"),
        )
