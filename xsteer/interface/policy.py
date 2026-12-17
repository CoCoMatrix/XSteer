"""What the evaluation loop expects from S1 and S2.

The standard observation and action formats, model templates, transports and the episode
loop live in xsteer.interface.policy_eval. Models usually run as policy servers
(xsteer.serving: websocket + msgpack), so model environments never have to match simulator
environments.
"""

from __future__ import annotations

from typing import Any, Protocol

from xsteer.schema.command import S1Capabilities, SteerCommand

# When the loop asks S2 for a new command. Fixed per platform, identical for all systems.
QUERY_TRIGGERS = ("start", "interval", "release", "request", "timeout")


class S1Policy(Protocol):
    capabilities: S1Capabilities

    def reset(self) -> None: ...

    def act(self, obs: dict[str, Any]) -> list[dict[str, Any]]:
        """Return an action chunk for a standard observation; obs["steer"] is the command."""
        ...


class S2Planner(Protocol):
    def reset(self, task_context: dict[str, Any]) -> None:
        """task_context: instruction (Instruct), demo (Imitate), past attempts (Iterate)."""
        ...

    def plan(self, obs: dict[str, Any], history: list[SteerCommand]) -> SteerCommand: ...
