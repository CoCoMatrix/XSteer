import socket
import threading

import numpy as np
from fakes import LineAdapter, SideExecutor, entry

from xsteer_learn import PassThrough, run_instruct
from xsteer_learn.remote import RemoteBrain, RemoteExecutor, pack, serve, unpack
from xsteer_learn.system import System


def _serve_in_background(model) -> str:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    threading.Thread(target=serve, args=(model, "127.0.0.1", port), daemon=True).start()
    for _ in range(100):
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.1).close()
            break
        except OSError:
            threading.Event().wait(0.05)
    return f"ws://127.0.0.1:{port}"


def test_arrays_round_trip():
    value = {"image": np.arange(12, dtype=np.uint8).reshape(2, 2, 3), "x": np.float32(1.5)}
    back = unpack(pack(value))
    assert back["image"].dtype == np.uint8 and (back["image"] == value["image"]).all()
    assert back["x"] == 1.5


def test_remote_system_matches_local():
    executor = RemoteExecutor(_serve_in_background(SideExecutor()))
    brain = RemoteBrain(_serve_in_background(PassThrough()))
    assert executor.capabilities.accepts == {"text"}
    rollout = run_instruct(
        LineAdapter(), entry("left"), 0, System("remote", brain, executor), max_steps=6
    )[0]
    assert rollout.success and rollout.steps == 3
