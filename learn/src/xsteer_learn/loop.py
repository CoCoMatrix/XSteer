"""Run a system on benchmark entries: one rollout, and the three tracks built from it.

Written against the benchmark's adapter and interfaces, so it can move into
the benchmark package (xsteer/tracks) once the benchmark takes over the evaluation loop.

Protocol:
- the brain is queried at the start and every `system.query_every` steps;
- the executor only receives slots it declared;
- the episode ends at native success or at `max_steps`.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from xsteer.platform import PlatformAdapter
from xsteer.schema.command import SteerCommand
from xsteer.schema.suite import SuiteEntry

from xsteer_learn.system import System

RecordCondition = Literal["real", "blind", "placebo", "mismatched"]


@dataclass
class Rollout:
    success: bool
    steps: int
    commands: list[SteerCommand]
    start_frame: np.ndarray = field(repr=False)
    end_frame: np.ndarray = field(repr=False)


def rollout(
    adapter: PlatformAdapter,
    entry: SuiteEntry,
    seed: int,
    system: System,
    *,
    max_steps: int,
    context: dict[str, Any] | None = None,
) -> Rollout:
    """One episode from the entry's initial state. `context` extends or overrides the
    task context the brain receives (instruction, demo, past attempts)."""
    obs = adapter.reset(entry, seed)
    task_context = {"instruction": obs.get("instruction") or entry.instruction, **(context or {})}
    system.brain.reset(task_context)
    system.executor.reset()
    start_frame = adapter.frame()

    commands: list[SteerCommand] = []
    t, success = 0, False
    while t < max_steps and not success:
        trigger = _trigger(t, commands, system.query_every)
        if trigger is not None:
            command = system.brain.plan(obs, commands).model_copy(
                update={"t": t, "trigger": trigger}
            )
            system.executor.capabilities.check(command)
            commands.append(command)
        for action in np.atleast_2d(system.executor.act(obs, commands[-1])):
            obs = adapter.step(action)
            t += 1
            success = bool(adapter.check_success(entry)["success"])
            if success or t >= max_steps:
                break
    return Rollout(success, t, commands, start_frame, adapter.frame())


def run_instruct(adapter, entry, seed, system, *, max_steps) -> list[Rollout]:
    return [rollout(adapter, entry, seed, system, max_steps=max_steps)]


def run_imitate(
    adapter, entry, seed, system, *, max_steps, with_instruction: bool = False
) -> list[Rollout]:
    """The demo comes from another scene or seed (entry.demo). By default the system gets
    no task text, so only the demo can tell it what to do."""
    if entry.demo is None:
        raise ValueError(f"{entry.entry_id} has no demo")
    context: dict[str, Any] = {"demo": entry.demo.model_dump(mode="json")}
    if not with_instruction:
        context["instruction"] = None
    return [rollout(adapter, entry, seed, system, max_steps=max_steps, context=context)]


def run_iterate(
    adapter,
    entry,
    seed,
    system,
    *,
    max_steps,
    condition: RecordCondition,
    mismatched_record: list[dict[str, Any]] | None = None,
) -> list[Rollout]:
    """Reset protocol: every attempt starts from the same initial state (same seed). Later
    attempts share one new sampling seed for the system, so record conditions differ only
    in what the brain is told:
    real = every failed attempt so far, blind = nothing, placebo = only that it failed,
    mismatched = the record of another item (passed in by the caller)."""
    if condition == "mismatched" and mismatched_record is None:
        raise ValueError("the mismatched condition needs another item's record")
    attempts = entry.iterate.max_attempts if entry.iterate else 3
    retry_seed = _derived_seed(entry.entry_id, seed)
    rollouts: list[Rollout] = []
    for k in range(attempts):
        context: dict[str, Any] = {
            "attempt": k + 1,
            "sampling_seed": seed if k == 0 else retry_seed,
        }
        if k > 0:
            context["record"] = _record(condition, rollouts, mismatched_record)
        result = rollout(adapter, entry, seed, system, max_steps=max_steps, context=context)
        rollouts.append(result)
        if result.success:
            break
    return rollouts


def attempt_record(result: Rollout) -> dict[str, Any]:
    """What the brain may see of one failed attempt: key frames and its own commands."""
    return {
        "outcome": "failed",
        "frames": [result.start_frame, result.end_frame],
        "commands": [c.model_dump(mode="json") for c in result.commands],
    }


def _record(condition, rollouts, mismatched_record):
    if condition == "real":
        return [attempt_record(r) for r in rollouts]
    if condition == "blind":
        return None
    if condition == "placebo":
        return [{"outcome": "failed"} for _ in rollouts]
    return mismatched_record


def _trigger(t: int, commands: list[SteerCommand], every: int | None) -> str | None:
    if not commands:
        return "start"
    if every and t - commands[-1].t >= every:
        return "interval"
    return None


def _derived_seed(entry_id: str, seed: int) -> int:
    return int.from_bytes(hashlib.sha256(f"{entry_id}/{seed}/retry".encode()).digest()[:4], "big")
