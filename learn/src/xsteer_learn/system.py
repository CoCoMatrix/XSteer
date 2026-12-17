"""A system under test is always a brain (S2) plus an executor (S1).

The three kinds of system share this shape, so one loop evaluates all of them:

- flat model:           PassThrough brain + a policy that reads only the task (or the demo)
- brain + executor:     a VLM / reference / scripted brain + a steerable executor
- frontier model direct: PassThrough brain + a frontier-model agent acting as the executor

The interfaces come from the benchmark (xsteer.interface.policy): an executor declares the
slots it accepts and the brain may only send those.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any

from xsteer.interface.policy import S1Policy, S2Planner
from xsteer.schema.command import ReferenceSlot, SteerCommand, TextLevel, TextSlot


@dataclass
class System:
    name: str
    brain: S2Planner
    executor: S1Policy
    # Steps between re-queries of the brain; it is always queried at the start. Fixed per
    # platform and identical for all systems (bandwidth parity).
    query_every: int | None = None

    def describe(self) -> dict[str, str]:
        return {"system": self.name, "s2": _label(self.brain), "s1": _label(self.executor)}


class PassThrough:
    """Forward the task unchanged: the instruction as task-level text and the demo (Imitate)
    as a reference. Flat models and frontier agents run behind it in the same loop."""

    def reset(self, task_context: dict[str, Any]) -> None:
        self._instruction = task_context.get("instruction")
        demo = task_context.get("demo")
        self._demo_uri = demo["uri"] if demo else None

    def plan(self, obs: dict[str, Any], history: list[SteerCommand]) -> SteerCommand:
        return SteerCommand(
            t=0,
            trigger="start",
            text=TextSlot(level=TextLevel.TASK, content=self._instruction)
            if self._instruction
            else None,
            reference=ReferenceSlot(demo_uri=self._demo_uri) if self._demo_uri else None,
        )


def build_system(config: dict[str, Any]) -> System:
    """Build a System from a config dict (see configs/systems/*.yaml)."""
    return System(
        name=config["name"],
        brain=_component(config["brain"], role="brain"),
        executor=_component(config["executor"], role="executor"),
        query_every=config.get("query_every"),
    )


def _component(spec: dict[str, Any], role: str):
    if "url" in spec:  # a model served from its own environment
        from xsteer_learn.remote import RemoteBrain, RemoteExecutor

        return RemoteBrain(spec["url"]) if role == "brain" else RemoteExecutor(spec["url"])
    return load_object(spec["target"])(**spec.get("kwargs", {}))


def load_object(target: str):
    """Resolve 'package.module:Name'."""
    module, _, name = target.partition(":")
    return getattr(importlib.import_module(module), name)


def _label(component: Any) -> str:
    return getattr(component, "name", type(component).__name__)
