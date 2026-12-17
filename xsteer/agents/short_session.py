"""Rebuild Codex sessions at eviction boundaries, keeping one evaluator and simulator."""

from __future__ import annotations

import json
import shutil
import socket
import socketserver
import sys
import tempfile
import threading
import time
from dataclasses import replace
from pathlib import Path

from xsteer.agents.cli_harness import HarnessError, run_cli
from xsteer.agents.e2e_tools import workspace_image
from xsteer.agents.iterate_memory import OperationWindow, operation_name
from xsteer.agents.memory_tools import MemoryTools, prepare_scratch


class BridgeClient:
    """Used only by the stdio MCP worker. Never expose socket paths as tool content."""

    def __init__(self, path):
        self.path = path

    def call(self, name, args):
        with socket.socket(socket.AF_UNIX) as sock:
            sock.connect(str(self.path))
            sock.sendall(json.dumps([name, args]).encode() + b"\n")
            with sock.makefile("rb") as stream:
                reply = json.loads(stream.readline())
        if reply is None:
            # The supervisor retires this CLI before dispatching the pending operation.
            # Do not let the CLI submit a continuation with the old context.
            sys.exit(0)
        return reply


class Generation:
    def __init__(self, root, source, window, first_message):
        self.root, self.source, self.window = root, source, window
        self.public = root / "public"
        self.public.mkdir(parents=True)
        self.scratch = root / "scratch"
        (self.public / "obs").mkdir()
        (self.public / "current").mkdir()
        (self.public / "README.md").write_bytes((source / "README.md").read_bytes())
        prepare_scratch(self.public, self.scratch)
        view = self.refresh()
        self.started_at = time.monotonic()
        self.first_call_at = None
        (root / "initial-window.json").write_text(json.dumps(view))
        self.snapshots = [view["metrics"]]
        self.first_message = first_message + (
            "\nCurrent B state and retained interactions: current/window.json. "
            "Read ranges with shell. Camera paths can be opened with view_images.\n"
            + json.dumps(
                {"current_state": window.state, "images": window.images}, ensure_ascii=False
            )
        )
        self.retire = threading.Event()
        self.pending = None
        self.retired_at = None
        self.error = None

    def refresh(self):
        view = self.window.projection()
        paths = set(view["latest_images"].values())
        for group in view["operations"]:
            paths.update(group["observations"].values())
        queries = [view["initial_queries"]] + [g["queries"] for g in view["operations"]]
        for group in queries:
            for event in group:
                if event["tool"] == "robot":
                    paths.update(event["feedback"].get("images", {}).values())
        for rel in paths:
            src = workspace_image(self.source, rel)
            if src is None or src.parent != self.source / "obs" or Path(rel).parent != Path("obs"):
                raise ValueError("unexpected camera reference in public robot response")
            shutil.copyfile(src, self.public / rel)
        for group in queries:
            for event in group:
                if event["tool"] == "view_images":
                    retained = [p for p in event["arguments"]["paths"] if p in paths]
                    event["arguments"]["paths"] = event["feedback"]["viewed"] = retained
        (self.public / "current/window.json").write_text(json.dumps(view, ensure_ascii=False))
        return view


def bridge_handler(gen, worker, window, config, dispatch):
    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            try:
                name, args = json.loads(self.rfile.readline())
                if gen.first_call_at is None:
                    gen.first_call_at = time.monotonic()
                if gen.retire.is_set():
                    result = None
                elif (
                    name == "robot"
                    and operation_name(args.get("command"))
                    and len(window.groups) == window.groups.maxlen
                    and not worker.finished
                ):
                    gen.pending = (name, args)
                    gen.retired_at = time.monotonic()
                    gen.retire.set()
                    result = None
                else:
                    result = dispatch(gen, name, args)
                    gen.refresh()
                self.wfile.write(json.dumps(result).encode() + b"\n")
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as exc:
                gen.error = exc
                gen.retire.set()

    return Handler


def run_short(
    run,
    config,
    robot,
    source,
    budget,
    *,
    launch=run_cli,
    rebuild_interval=None,
    max_information_calls=None,
):
    """Use the benchmark CLI and MCP schema for every generation; no model client here."""
    if rebuild_interval is None:
        rebuild_interval = config.refresh_interval
    if type(rebuild_interval) is not int or rebuild_interval < 1:
        raise ValueError("positive rebuild interval required")
    root = run.log_dir
    source = source.resolve()
    start = time.monotonic()
    generations = []
    overhead = []
    deadline = start + run.timeout_s

    def clock():
        return robot._request("/memory-clock")

    initial = robot.command("status")
    current = clock()
    window = OperationWindow(
        replace(config, k=config.k + rebuild_interval - 1),
        run.first_message,
        initial,
        initial["images"],
        step=current["step"],
        seconds=current["seconds"],
    )
    worker = None
    preparation_started = start

    def dispatch(gen, name, args):
        previous_calls = worker.calls
        content, error = worker.call(name, args)
        if name == "robot" and worker.calls > previous_calls:
            try:
                reply = json.loads(content[0]["text"])
            except (TypeError, ValueError):
                reply = {}
            # A rejected move may carry no image or state. Keep the last snapshot.
            snapshot = window.state
            if "state" in reply and "images" in reply:
                snapshot = {
                    k: reply[k]
                    for k in ("state", "base", "images", "budget", "budget_left")
                    if k in reply
                }
            elif operation_name(args.get("command")) or worker.finished:
                snapshot = robot.command("status")
            if len(content) > 1:
                reply["tool_messages"] = [c["text"] for c in content[1:] if c["type"] == "text"]
            counters = clock()
            verb = str(args.get("command", "")).split(maxsplit=1)
            if operation_name(args.get("command")) or (
                verb and verb[0] in {"status", "observe", "help", "finish", "give_up", "done"}
            ):
                # Query arguments beyond the verb have no effect on the controller.
                # Do not let an ignored status/help argument act as a persistent note.
                retained_args = (
                    args if operation_name(args.get("command")) else {"command": verb[0]}
                )
                window.complete(
                    name,
                    retained_args,
                    reply,
                    state=snapshot,
                    images=snapshot["images"],
                    step=counters["step"],
                    seconds=counters["seconds"],
                )
        elif name == "view_images" and not error:
            # Only original cameras have operation provenance. Scratch files, shell
            # output and plans live within this generation and are never re-injected.
            paths = args.get("paths", [])
            paths = [paths] if isinstance(paths, str) else paths
            allowed = set(window.images.values())
            for group in window.groups:
                allowed.update(group["observations"].values())
            visible = [p for p in paths if p in allowed]
            if visible:
                window.complete(
                    name,
                    {"paths": visible},
                    {"viewed": visible},
                    state=window.state,
                    images=window.images,
                    step=window.step,
                    seconds=window.seconds,
                )
        # window.json and original images are evaluator-owned. The model's notes
        # and shell output remain in the native thread during its lifetime.
        metrics = window.projection()["metrics"]
        gen.snapshots.append(metrics)
        with (root / "windows.jsonl").open("a") as out:
            out.write(
                json.dumps(dict(generation=gen.root.name, tool_call=worker.calls, **metrics)) + "\n"
            )
        return content, error

    for generation_id in range(budget + 1):
        gen = Generation(root / f"generation-{generation_id:04}", source, window, run.first_message)
        if worker is None:
            worker = MemoryTools(
                robot,
                gen.public,
                budget,
                root / "mcp_transcript.jsonl",
                scratch=gen.scratch,
                max_information_calls=max_information_calls,
            )
        else:
            worker.workspace, worker.scratch = gen.public, gen.scratch
        overhead.append(time.monotonic() - preparation_started)
        # mode 0700 tempdir. Each generation has a different socket. The model-facing
        # shell has neither this mount nor the host network namespace.
        with tempfile.TemporaryDirectory(prefix="iterate-memory-") as directory:
            endpoint = Path(directory) / "mcp"

            with socketserver.UnixStreamServer(
                str(endpoint), bridge_handler(gen, worker, window, config, dispatch)
            ) as server:
                thread = threading.Thread(
                    target=server.serve_forever, kwargs={"poll_interval": 0.025}, daemon=True
                )
                thread.start()
                try:
                    segment = replace(
                        run,
                        first_message=gen.first_message,
                        log_dir=gen.root,
                        mcp_command=[*run.mcp_command[:2], "--memory-bridge", str(endpoint)],
                        timeout_s=max(0, deadline - time.monotonic()),
                        retire_signal=gen.retire,
                    )
                    record = launch(segment)
                finally:
                    server.shutdown()
                    thread.join()
        preparation_started = time.monotonic()
        record["retirement_cleanup_s"] = (
            preparation_started - gen.retired_at if gen.retired_at is not None else 0
        )
        if gen.error:
            raise HarnessError(f"short memory tool failed: {gen.error}")
        usage_path = gen.root / "request-usage.json"
        if usage_path.exists():
            for receipt in json.loads(usage_path.read_text()):
                index = receipt["completed_calls"]
                if 0 <= index < len(gen.snapshots):
                    metrics = dict(
                        gen.snapshots[index], input_tokens=receipt["usage"]["input_tokens"]
                    )
                    with (root / "model-windows.jsonl").open("a") as out:
                        out.write(
                            json.dumps(
                                dict(
                                    generation=gen.root.name,
                                    response_id=receipt["response_id"],
                                    **metrics,
                                )
                            )
                            + "\n"
                        )
        record["launch_to_first_tool_s"] = (
            gen.first_call_at - gen.started_at if gen.first_call_at is not None else None
        )
        generations.append(record)
        if gen.pending is None:
            break
        if record.get("timed_out") or time.monotonic() >= deadline:
            raise HarnessError("short memory session exceeded the original wall-time budget")
        # No client is connected. Execute precisely once, using the existing simulator
        # and the original shared ToolCore budget. The new response first appears in
        # the new window. Do not copy the old shell workspace or any CLI state.
        if rebuild_interval > 1:
            # Drop the old block only after the previous CLI and its MCP have exited.
            window.initial_queries.clear()
            while len(window.groups) >= config.k:
                window.groups.popleft()
        dispatch(gen, *gen.pending)
        preparation_started = time.monotonic()
    else:
        raise HarnessError("exhausted session generations")
    totals = {
        key: sum((r.get("usage") or {}).get(key, 0) for r in generations)
        for key in ("input_tokens", "cached_input_tokens", "output_tokens")
    }
    result = dict(
        generations[-1],
        usage=totals,
        wall_s=time.monotonic() - start,
        generations=len(generations),
        projection_setup_s=overhead,
        tool_calls=worker.calls,
        launch_to_first_tool_s=[r["launch_to_first_tool_s"] for r in generations],
    )
    result["retirement_cleanup_s"] = [r["retirement_cleanup_s"] for r in generations]
    result["cli_start_to_thread_s"] = [r.get("cli_start_to_thread_s") for r in generations]
    (root / "harness.json").write_text(json.dumps(result, indent=2))
    return result
