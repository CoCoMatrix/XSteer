"""Instruct track: the task arrives as a text instruction; S2 steers S1 through the interface.

Spec: docs/specs/instruct.md. The loop is xsteer.interface.policy_eval.run_episode, which
Instruct uses as is; Imitate adds its demo as task context.
"""

from __future__ import annotations

from xsteer.interface.policy_eval import run_episode

__all__ = ["run_episode"]
