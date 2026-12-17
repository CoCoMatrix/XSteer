"""Serve one PolicyModel or PlannerModel over websocket.

Wire protocol (xsteer-serve/1), every frame msgpack:
  on connect  server -> {"protocol", "interface_version", "model": describe()}
  request     client -> {"id": int, "method": str, "payload": any}
  response    server -> {"id": int, "ok": true, "result": any}
                     or {"id": int, "ok": false, "error": str}
Methods: xsteer.interface.policy_eval.SERVED_METHODS. The model is loaded before the port
opens, so a client that connects early just retries. Calls are serialized: one model, one
episode at a time per server process.
"""

from __future__ import annotations

import logging
import threading
import traceback
from typing import Any

from websockets.exceptions import ConnectionClosed
from websockets.sync.server import serve

from xsteer.conventions import INTERFACE_VERSION
from xsteer.interface.policy_eval import dispatch
from xsteer.serving import PROTOCOL
from xsteer.serving.codec import pack, unpack

log = logging.getLogger(__name__)

# No keepalive pings: a simulator reset can hold the client's GIL for longer than any ping
# timeout, and a closed connection ends the whole evaluation. Requests have their own timeout.
SOCKET = {"max_size": None, "compression": None, "ping_interval": None}


class PolicyServer:
    def __init__(self, model: Any, host: str = "0.0.0.0", port: int = 8000):
        self.model = model
        self.host = host
        self.port = port
        self._lock = threading.Lock()
        self._server = None

    def hello(self) -> dict[str, Any]:
        return {
            "protocol": PROTOCOL,
            "interface_version": INTERFACE_VERSION,
            "model": self.model.describe(),
        }

    def _handle(self, websocket) -> None:
        websocket.send(pack(self.hello()))
        try:
            for message in websocket:
                request = unpack(message)
                request_id = request.get("id")
                try:
                    with self._lock:
                        result = dispatch(self.model, request["method"], request.get("payload"))
                    reply = {"id": request_id, "ok": True, "result": result}
                except Exception as exc:  # report to the client, keep serving
                    log.error("call %s failed:\n%s", request.get("method"), traceback.format_exc())
                    reply = {"id": request_id, "ok": False, "error": f"{type(exc).__name__}: {exc}"}
                websocket.send(pack(reply))
        except ConnectionClosed:
            pass

    def serve_forever(self) -> None:
        with serve(self._handle, self.host, self.port, **SOCKET) as server:
            self._server = server
            log.info("serving %s on %s:%s", type(self.model).__name__, self.host, self.port)
            server.serve_forever()

    def start_in_thread(self) -> threading.Thread:
        """For tests and same-process runs; returns once the port is listening."""
        ready = threading.Event()

        def run():
            with serve(self._handle, self.host, self.port, **SOCKET) as server:
                self._server = server
                self.port = server.socket.getsockname()[1]
                ready.set()
                server.serve_forever()

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        if not ready.wait(30):
            raise RuntimeError("policy server did not start")
        return thread

    def shutdown(self) -> None:
        if self._server is not None:
            self._server.shutdown()
