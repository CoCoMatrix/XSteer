"""Synchronous client for PolicyServer; a Transport for xsteer.interface.policy_eval."""

from __future__ import annotations

import time
from typing import Any

from websockets.exceptions import ConnectionClosed
from websockets.sync.client import connect

from xsteer.conventions import INTERFACE_VERSION
from xsteer.interface.policy_eval import TransportError
from xsteer.serving import PROTOCOL
from xsteer.serving.codec import pack, unpack


class PolicyCallError(RuntimeError):
    """The model raised on the server; the full traceback is in the server log."""


class PolicyClient:
    def __init__(
        self,
        host: str,
        port: int,
        *,
        connect_timeout_s: float = 900.0,  # cold start: large models load before the port opens
        retry_delay_s: float = 5.0,
        request_timeout_s: float | None = 300.0,
    ):
        self.url = f"ws://{host}:{port}"
        self.request_timeout_s = request_timeout_s
        deadline = time.monotonic() + connect_timeout_s
        while True:
            try:
                self._ws = connect(
                    self.url,
                    max_size=None,
                    compression=None,
                    open_timeout=30,
                    ping_interval=None,  # see server.SOCKET
                )
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(retry_delay_s)
        self.server_info = unpack(self._ws.recv(timeout=60))
        if self.server_info.get("protocol") != PROTOCOL:
            raise RuntimeError(f"{self.url} speaks {self.server_info.get('protocol')!r}")
        if self.server_info.get("interface_version") != INTERFACE_VERSION:
            raise RuntimeError(
                f"{self.url} uses interface {self.server_info.get('interface_version')}, "
                f"this client {INTERFACE_VERSION}"
            )
        self._next_id = 0

    def call(self, method: str, payload: Any = None) -> Any:
        if method == "describe":
            return self.server_info["model"]
        self._next_id += 1
        request = pack({"id": self._next_id, "method": method, "payload": payload})
        try:
            self._ws.send(request)
            reply = unpack(self._ws.recv(timeout=self.request_timeout_s))
        except (ConnectionClosed, OSError) as exc:  # OSError includes TimeoutError
            raise TransportError(f"{self.url} {method}: {type(exc).__name__}: {exc}") from exc
        if reply.get("id") != self._next_id:
            raise TransportError(f"reply id {reply.get('id')} for request {self._next_id}")
        if not reply["ok"]:
            raise PolicyCallError(f"{method}: {reply['error']}")
        return reply["result"]

    def close(self) -> None:
        self._ws.close()

    def __enter__(self) -> PolicyClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
