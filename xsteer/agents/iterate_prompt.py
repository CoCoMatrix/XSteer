"""Initial Iterate prompt, assembled only from an already scoped public README and metadata."""

from collections.abc import Mapping
from dataclasses import dataclass

HARNESSES = ("generic", "experience_aware")
MEMORY_MODES = ("cross_attempt", "full", "short")

COMMON = """Before acting, inspect the current scene, identify the task goal, and form a plan.
During execution, compare the observed effects of each action with what you intended.
Learn from successful and unsuccessful interactions in the history available to you.
If an action is ineffective, use observations and feedback to infer possible causes and
adjust your next action. Revise your plan when new evidence challenges your assumptions.
Before declaring completion, verify the actual task goal against current evidence."""

CROSS = """You can inspect the complete interaction history of the previous attempt at this task
and the complete interaction history of the current attempt.

Previous attempt outcome: {outcome}
The environment evaluator determined this outcome. The previous agent's completion
statement may be inaccurate. The record contains actual observations, actions, and
feedback. It can include useful behavior, ineffective actions, and incorrect judgments.
Assess the evidence yourself, without assuming the previous agent had expert knowledge.

Before your first robot task action, review relevant parts of the previous history.
Briefly record in this conversation the outcome, what worked, possible mistakes or causes
of failure, and how you plan to adjust based on the current scene. Express uncertainty
where the evidence is inconclusive. The layout may have changed. Check whether each
lesson transfers before reusing coordinates, action sequences, or completion judgments.
Treat the record as evidence and continue adapting to current observations and feedback.

History access:
{access}"""

FULL = """You have access to the complete interaction history of the current attempt.
No previous-attempt experience is available. Use this attempt's observations and action
feedback to identify effective and ineffective behavior and improve subsequent decisions."""

SHORT = """You have access to the most recent {k} robot interactions and their feedback in
the current attempt, together with the current robot state and latest observations.
Earlier interactions and previous-attempt experience are unavailable. Use the current
observations and recent feedback to decide what to do next."""


@dataclass(frozen=True)
class EpisodePrompt:
    harness: str
    memory_mode: str | None
    memory_k: int | None
    first_message: str


def assemble_prompt(
    base_message: str, *, harness: str = "generic", metadata: Mapping | None = None
) -> EpisodePrompt:
    """Preserve the exact control prompt. The provider owns visibility and session scoping."""
    if harness not in HARNESSES:
        raise ValueError(f"unknown Iterate harness: {harness}")
    if metadata is None:
        if harness == "generic":
            return EpisodePrompt(harness, None, None, base_message)
        raise ValueError("experience_aware requires active History Interface metadata")
    if not isinstance(metadata, Mapping):
        raise ValueError("expected History Interface metadata mapping")
    mode = metadata.get("memory_mode")
    if mode not in MEMORY_MODES:
        raise ValueError("unknown or missing memory_mode")
    k = metadata.get("memory_k", 5 if mode == "short" else None)
    if mode == "short" and (type(k) is not int or k < 1):
        raise ValueError("short memory_k must be a positive integer")
    if mode != "short" and k is not None:
        raise ValueError("memory_k applies only to short")
    if metadata.get("previous_history_available") is not (mode == "cross_attempt"):
        raise ValueError("previous_history_available disagrees with memory_mode")
    if harness == "generic":
        return EpisodePrompt(harness, mode, k, base_message)
    if mode == "cross_attempt":
        outcome = metadata.get("previous_outcome")
        if type(outcome) is bool:
            outcome = "SUCCESS" if outcome else "FAILURE"
        if isinstance(outcome, str):
            outcome = outcome.upper()
        if outcome not in ("SUCCESS", "FAILURE"):
            raise ValueError("cross_attempt requires the evaluator's SUCCESS or FAILURE")
        access = metadata.get("history_access_description")
        if not isinstance(access, str) or not access.strip():
            raise ValueError("cross_attempt requires public history access instructions")
        guidance = CROSS.format(outcome=outcome, access=access.strip())
    elif mode == "short":
        interval = metadata.get("refresh_interval", 1)
        if type(interval) is not int or interval < 1:
            raise ValueError("refresh_interval must be a positive integer")
        if interval == 1:
            guidance = SHORT.format(k=k)
        else:
            guidance = (
                f"Your memory initially grows from the start of this attempt. After "
                f"operation {k + interval} and every {interval} robot operations thereafter, "
                f"the conversation restarts with the most recent {k} robot interactions, "
                f"their feedback and observations. Between restarts you can access up to "
                f"{k + interval - 1} interactions. Current robot state and the latest observations "
                "remain available. Earlier blocks and previous-attempt experience are unavailable."
            )
    else:
        guidance = FULL
    return EpisodePrompt(harness, mode, k, f"{base_message}\n\n{COMMON}\n\n{guidance}\n")
