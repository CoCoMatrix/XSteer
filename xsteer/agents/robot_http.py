"""Serve one RobotSession over local HTTP, for the tool layer that runs the model.

    POST /robot   {"command": "move_eef x=0.3"}   -> the session's reply (JSON)
    GET  /readme                                 -> {"text": task README}
    GET  /health                                 -> {"ok": true, "finished": bool}

Requests carry `Authorization: Bearer <token>` when a token is set. The simulator is single
threaded, so requests are handled one at a time.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

from xsteer.agents.e2e_harness import RobotSession
from xsteer.interface.policy_eval import _json_safe


def make_server(
    session: RobotSession,
    host: str = "127.0.0.1",
    port: int = 0,
    token: str | None = None,
    on_finish: Callable[[RobotSession], None] | None = None,
    on_video: Callable[[RobotSession], dict[str, Any]] | None = None,
) -> HTTPServer:
    finished_reported = False

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:  # keep stderr for real errors
            pass

        def _authorized(self) -> bool:
            if token is None or self.headers.get("Authorization") == f"Bearer {token}":
                return True
            self._send(401, {"ok": False, "error": "unauthorized"})
            return False

        def _send(self, code: int, body: dict[str, Any]) -> None:
            data = json.dumps(_json_safe(body)).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            if not self._authorized():
                return
            if self.path == "/readme":
                self._send(200, {"text": session.readme()})
            elif self.path == "/memory-clock":
                env = session.adapter.env
                if session.adapter.name == "robocasa365":
                    seconds = session.replay.rc_seconds
                else:
                    ticks = getattr(env, "history_physics_ticks", 0) - (
                        session.replay.initial_physics_tick or 0
                    )
                    if session.outcome and session.outcome.evaluation:
                        ticks -= session.outcome.evaluation.get("terminal_validation_ticks", 0)
                    seconds = ticks * float(env.scene.get_timestep())
                self._send(200, {"step": session.step, "seconds": seconds})
            elif self.path == "/health":
                self._send(
                    200,
                    {
                        "ok": True,
                        "finished": session.finished,
                        "max_commands": session.config.max_commands,
                        "max_steps": session.config.max_steps,
                    },
                )
            else:
                self._send(404, {"ok": False, "error": "not found"})

        def do_POST(self) -> None:
            nonlocal finished_reported
            if not self._authorized():
                return
            if self.path == "/render_video":
                # For the runner once the episode is over (the agent's MCP server only
                # forwards /robot): render the replay video before the server stops.
                if on_video is None or not session.finished:
                    self._send(409, {"ok": False, "error": "no video before the episode is over"})
                    return
                try:
                    self._send(200, {"ok": True} | on_video(session))
                except Exception as err:  # a failed video must not lose the episode
                    self._send(500, {"ok": False, "error": f"{type(err).__name__}: {err}"})
                return
            if self.path != "/robot":
                self._send(404, {"ok": False, "error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(length) or b"{}")
                command = body["command"]
            except (ValueError, KeyError, TypeError):
                self._send(400, {"ok": False, "error": 'send {"command": "<robot command>"}'})
                return
            try:
                reply = session.handle(command)
            except Exception as err:
                # A simulator or harness failure is not the model's: end the episode with an
                # "infrastructure:" reason (the runner records it as invalid, to be rerun) and
                # tell the agent plainly instead of dropping the connection.
                import traceback

                traceback.print_exc()
                if not session.finished:
                    session._finish(f"infrastructure: {type(err).__name__}: {err}")
                reply = {
                    "ok": False,
                    "error": "the simulator failed; the episode is over (not your fault). Stop.",
                    "episode_over": True,
                }
            # Record the result before the agent hears that the episode is over.
            if session.finished and not finished_reported and on_finish is not None:
                finished_reported = True
                on_finish(session)
            self._send(200, reply)

    return HTTPServer((host, port), Handler)


def set_aside(path: Path) -> Path | None:
    """Move an earlier attempt's file or directory to `<name>.prev-<UTC time>` (kept, not reused).

    A rerun of the same (entry, seed), e.g. after a model API failure, must start clean: the
    agent must not see the earlier attempt's observations, and logs must not mix attempts.
    """
    import time as _time

    if not path.exists():
        return None
    target = path.with_name(f"{path.name}.prev-{_time.strftime('%Y%m%dT%H%M%S', _time.gmtime())}")
    path.rename(target)
    return target


def append_result(path: Path, line: str) -> None:
    """Append one result row; episodes of a run may finish at the same time."""
    import fcntl

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.write(line.rstrip("\n") + "\n")
