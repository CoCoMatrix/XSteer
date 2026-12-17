"""Serve a brain or an executor from its own environment, and call it from the evaluation.

Model stacks (openpi, OpenWAM, vLLM, ...) conflict with each other and with simulators, so
each model runs as a websocket server in its own environment (openpi style). The simulator
process only needs this light client.
"""

from __future__ import annotations

import traceback
from contextlib import ExitStack
from typing import Any

import msgpack
import numpy as np
from pydantic import BaseModel
from websockets.sync.client import connect
from websockets.sync.server import serve as _serve
from xsteer.schema.command import S1Capabilities, SteerCommand

_NDARRAY = 1


def pack(obj: Any) -> bytes:
    return msgpack.packb(obj, default=_encode, use_bin_type=True)


def unpack(data: bytes) -> Any:
    return msgpack.unpackb(data, ext_hook=_decode, raw=False)


def serve(model: Any, host: str = "0.0.0.0", port: int = 8000) -> None:
    """Serve an executor (capabilities, reset, act) or a brain (reset, plan) until stopped."""

    def handle(ws) -> None:
        for message in ws:
            request = unpack(message)
            try:
                ws.send(pack({"result": _dispatch(model, request)}))
            except Exception:  # report to the caller instead of dropping the connection
                ws.send(pack({"error": traceback.format_exc()}))

    with _serve(handle, host, port, max_size=None) as server:
        server.serve_forever()


class RemoteExecutor:
    """An S1Policy whose model runs behind `serve`."""

    def __init__(self, url: str) -> None:
        self._client = _Client(url)
        self.name = url
        self.capabilities = S1Capabilities.model_validate(self._client.call("capabilities"))

    def reset(self) -> None:
        self._client.call("reset")

    def act(self, obs: dict[str, Any], command: SteerCommand | None) -> np.ndarray:
        return np.asarray(self._client.call("act", obs=obs, command=command))


class RemoteBrain:
    """An S2Planner whose model runs behind `serve`."""

    def __init__(self, url: str) -> None:
        self._client = _Client(url)
        self.name = url

    def reset(self, task_context: dict[str, Any]) -> None:
        self._client.call("reset", task_context=task_context)

    def plan(self, obs: dict[str, Any], history: list[SteerCommand]) -> SteerCommand:
        return SteerCommand.model_validate(self._client.call("plan", obs=obs, history=history))


class _Client:
    """One connection for the client's lifetime; closed when the process exits."""

    def __init__(self, url: str) -> None:
        self._connection = ExitStack()
        self._ws = self._connection.enter_context(connect(url, max_size=None))

    def call(self, method: str, **kwargs: Any) -> Any:
        self._ws.send(pack({"method": method, **kwargs}))
        reply = unpack(self._ws.recv())
        if "error" in reply:
            raise RuntimeError(f"remote {method} failed:\n{reply['error']}")
        return reply["result"]


def _dispatch(model: Any, request: dict[str, Any]) -> Any:
    method = request.pop("method")
    if method == "capabilities":
        return model.capabilities
    if method == "reset":
        return model.reset(**request)
    if method == "act":
        command = request["command"]
        return model.act(request["obs"], command and SteerCommand.model_validate(command))
    if method == "plan":
        history = [SteerCommand.model_validate(c) for c in request["history"]]
        return model.plan(request["obs"], history)
    raise ValueError(f"unknown method {method!r}")


def _encode(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        header = msgpack.packb([obj.dtype.str, list(obj.shape)])
        return msgpack.ExtType(_NDARRAY, header + np.ascontiguousarray(obj).tobytes())
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, BaseModel):
        return obj.model_dump(mode="json")
    if isinstance(obj, (set, frozenset)):
        return sorted(obj)
    raise TypeError(f"cannot serialize {type(obj).__name__}")


def _decode(code: int, data: bytes) -> Any:
    if code != _NDARRAY:
        return msgpack.ExtType(code, data)
    unpacker = msgpack.Unpacker(raw=False)
    unpacker.feed(data)
    dtype, shape = next(unpacker)
    return np.frombuffer(data[unpacker.tell() :], dtype=dtype).reshape(shape)
