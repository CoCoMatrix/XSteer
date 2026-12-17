"""planexec S1: the executor half of the planner + executor baseline.

One entry point for every executor variant; `executor` in deploy.yml picks the backend.
The wrapper turns the standard observation into an ExecutorInput, keeping the latest S2
text and canvas across commands (a canvas-only command keeps the previous subtask text,
whereas obs["instruction"] falls back to the task instruction).
"""

# No `from __future__ import annotations`: load_model execs this file without registering it
# in sys.modules, and dataclasses then cannot resolve string annotations.
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from xsteer.interface.policy_eval import PolicyModel
from xsteer.schema.command import S1Capabilities, TextLevel


@dataclass
class ExecutorInput:
    step: int
    images: dict[str, np.ndarray]  # standard camera name -> H×W×3 uint8 RGB
    state: dict[str, np.ndarray]  # <arm>_joint_pos, <arm>_gripper, <arm>_ee_pose if reported
    task: str | None  # the entry instruction
    text: str | None  # latest S2 text, else the task instruction
    text_level: str | None  # level of `text` when it came from S2
    text_form: str | None  # "natural" or "lcoord" (coordinates written in the text)
    canvas_jpeg: bytes | None  # latest S2 canvas frame (marks drawn), else None
    canvas_elements: dict[str, bytes]  # each mark of that canvas drawn alone {kind: JPEG}
    goal_image: bytes | None  # goal image of the current subtask (encoded file), else None
    goal_image_uri: str | None  # its path when S2 gave one, else None
    command_t: int | None  # step at which the latest S2 command was issued


class Executor(Protocol):
    """Optional attributes: `action_type` (default "joint"), `observe_every_step` (default
    False) and `observe(inp)`, called with every observation inside a chunk if set."""

    def reset(self, seed: int | None = None) -> None: ...

    def act(self, inp: ExecutorInput) -> list[dict[str, Any]]: ...


class HoldExecutor:
    """Holds every arm at its current joint position. For wiring tests only."""

    def __init__(self, config: dict[str, Any]):
        self.chunk_size = int(config.get("chunk_size", 8))

    def reset(self, seed: int | None = None) -> None:
        pass

    def act(self, inp: ExecutorInput) -> list[dict[str, Any]]:
        action = {k: v.copy() for k, v in inp.state.items() if k.endswith(("joint_pos", "gripper"))}
        return [action] * self.chunk_size


def lingbot_va(config: dict[str, Any]) -> Executor:
    """LingBot-VA with the S2 canvas in its prefix (xsteer_learn.methods.planexec.lingbot_va);
    needs the lingbot environment, so it is imported only when selected."""
    from xsteer_learn.methods.planexec.lingbot_va.infer import LingbotVAExecutor

    return LingbotVAExecutor(config)


def openwam(config: dict[str, Any]) -> Executor:
    """OpenWAM with the S2 canvas as prefix images (xsteer_learn.methods.planexec.openwam_s1);
    needs the openwam environment, so it is imported only when selected."""
    from xsteer_learn.methods.planexec.openwam_s1.infer import OpenWAMExecutor

    return OpenWAMExecutor(config)


# Backend name -> factory(config). Real executors register here.
EXECUTORS = {"hold": HoldExecutor, "lingbot_va": lingbot_va, "openwam": openwam}


class Model(PolicyModel):
    def __init__(self, config: dict[str, Any]):
        super().__init__(config)
        self.capabilities = S1Capabilities(
            accepts=set(config.get("accepts", ["text"])),
            text_levels={TextLevel(level) for level in config.get("text_levels", ["task"])},
        )
        name = config.get("executor", "hold")
        if name not in EXECUTORS:
            raise ValueError(f"unknown executor {name!r}; known: {sorted(EXECUTORS)}")
        self.executor: Executor = EXECUTORS[name](config)
        self.action_type = getattr(self.executor, "action_type", "joint")
        self.observe_every_step = getattr(self.executor, "observe_every_step", False)
        self.reset()

    def reset(self, seed: int | None = None) -> None:
        """`seed` is the episode seed; executors that sample reseed from it."""
        self.task: str | None = None
        self.text: str | None = None
        self.text_level: str | None = None
        self.text_form: str | None = None
        self.goal_image: bytes | None = None
        self.goal_image_uri: str | None = None
        self.canvas_jpeg: bytes | None = None
        self.canvas_elements: dict[str, bytes] = {}
        self.canvas_marks: dict[str, Any] | None = None
        self.command_t: int | None = None
        self.executor.reset(seed)

    def _update_steer(self, obs: dict[str, Any]) -> None:
        steer = obs["steer"]
        if steer is None:
            # No S2 (or not yet): obs["instruction"] is the task instruction.
            self.task = self.task or obs["instruction"]
            return
        if steer["t"] == self.command_t:
            return
        self.command_t = steer["t"]
        if steer.get("text") is not None:
            self.text = steer["text"]["content"]
            self.text_level = steer["text"]["level"]
            self.text_form = steer["text"].get("form", "natural")
        if steer.get("canvas") is not None:
            marks = {
                k: v for k, v in steer["canvas"].items() if k not in ("image_jpeg", "element_jpegs")
            }
            # The loop draws every command on its own frame. g1 marks belong to the subtask's
            # first frame, so a resent canvas with the same marks keeps the first drawing.
            if marks != self.canvas_marks:
                self.canvas_jpeg = steer["canvas"]["image_jpeg"]
                self.canvas_elements = dict(steer["canvas"].get("element_jpegs") or {})
                self.canvas_marks = marks
        elif steer.get("text") is not None:
            self.canvas_jpeg = self.canvas_marks = None  # a text-only command clears marks
            self.canvas_elements = {}
        # A goal image belongs to one subtask: a command without one clears it.
        reference = steer.get("reference") or {}
        self.goal_image_uri = reference.get("goal_image_uri")
        self.goal_image = reference.get("goal_image")
        if self.goal_image is None and self.goal_image_uri:  # S2 on a shared file system
            with open(self.goal_image_uri, "rb") as f:
                self.goal_image = f.read()

    def _input(self, obs: dict[str, Any]) -> ExecutorInput:
        return ExecutorInput(
            step=obs["step"],
            images={k: np.asarray(v) for k, v in obs["images"].items()},
            state={k: np.asarray(v, dtype=float) for k, v in obs["state"].items()},
            task=self.task,
            text=self.text if self.text is not None else obs["instruction"],
            text_level=self.text_level,
            text_form=self.text_form,
            goal_image=self.goal_image,
            goal_image_uri=self.goal_image_uri,
            canvas_jpeg=self.canvas_jpeg,
            canvas_elements=self.canvas_elements,
            command_t=self.command_t,
        )

    def act(self, obs: dict[str, Any]) -> list[dict[str, Any]]:
        self._update_steer(obs)
        return self.executor.act(self._input(obs))

    def observe(self, obs: dict[str, Any]) -> None:
        # Inside a chunk: S2 only plans between chunks, so the steer state is unchanged.
        self.executor.observe(self._input(obs))
