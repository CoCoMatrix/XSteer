# ruff: noqa: E402
"""Drive the stock npm CLI with scripted Responses while keeping the simulator alive."""

import argparse
import gzip
import json
import os
import shutil
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from mock_responses import mock_stream
from test_memory_v4 import Robot

from xsteer.agents.cli_harness import CLIRun
from xsteer.agents.iterate_memory import MemoryConfig
from xsteer.agents.iterate_prompt import assemble_prompt
from xsteer.agents.short_session import run_short


def exercise(binary, out, interval, k=5):
    config = MemoryConfig("short", k, interval)
    requests = []
    script = []
    for n in range(1, 32):
        script.append(("robot", {"command": f"move_eef x={n}"}))
        if n == 1:
            script.append(("shell", {"command": "echo OLD_PLAN_MARK > old_note"}))
        if n >= k + interval and (n - k) % interval == 0:
            script.append(
                (
                    "shell",
                    {
                        "command": (
                            "test ! -e old_note && test ! -e history && "
                            f"test ! -e obs/s{n - k:05}_move_eef_head.jpg && "
                            f"test -r obs/s{n - k + 1:05}_move_eef_head.jpg"
                        )
                    },
                )
            )
        if n in [2, 10, 15, 30]:
            script.append(("view_images", {"paths": [f"obs/s{n:05}_move_eef_head.jpg"]}))
    script.append(("robot", {"command": "finish reason=complete"}))

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            data = mock_stream(len(requests), False, script)
            requests.append(req)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    with (
        ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server,
        tempfile.TemporaryDirectory() as tmp,
    ):
        threading.Thread(target=server.serve_forever, daemon=True).start()
        root = Path(tmp)
        source = root / "sim"
        (source / "obs").mkdir(parents=True)
        (source / "README.md").write_text("Mock task and controls")
        robot = Robot(source)
        prompt = assemble_prompt(
            "Mock task and controls", harness="experience_aware", metadata=config.metadata()
        )
        run = CLIRun(
            "codex",
            "gpt-6.2-sol",
            "high",
            "apikey",
            [sys.executable, str(ROOT / "scripts/e2e_mcp_server.py")],
            prompt.first_message,
            root,
            timeout_s=300,
        )
        with patch.dict(
            os.environ,
            XSTEER_CODEX_BIN=binary,
            XSTEER_OPENAI_BASE_URL=f"http://127.0.0.1:{server.server_port}/v1",
            OPENAI_API_KEY="local-verification",
            NO_PROXY="127.0.0.1",
            no_proxy="127.0.0.1",
        ):
            result = run_short(run, config, robot, source, 100)
        server.shutdown()
        assert result["exit_code"] == 0 and robot.n == 31
        assert [x for x in robot.commands if x.startswith("move_eef")] == [
            f"move_eef x={n}" for n in range(1, 32)
        ]
        logs = [
            json.loads(line) for line in (root / "mcp_transcript.jsonl").read_text().splitlines()
        ]
        windows = [json.loads(line) for line in (root / "windows.jsonl").read_text().splitlines()]
        n = 0
        for log, window in zip(logs, windows, strict=True):
            if log["name"] == "robot" and log["arguments"]["command"].startswith("move_eef"):
                n += 1
            expected = n if n < k + interval else k + (n - k) % interval
            assert window["robot_commands"] == expected and window["control_steps"] == 3 * expected
            assert abs(window["sim_seconds"] - 0.125 * expected) < 1e-8
            if log["name"] == "shell":
                assert not log["is_error"]
        out.mkdir(parents=True, exist_ok=True)
        gens = sorted(root.glob("generation-*"))
        ids = []
        for i, g in enumerate(gens):
            view = json.loads((g / "initial-window.json").read_text())
            ids.append(json.loads((g / "harness.json").read_text())["cli_session_id"])
            if i:
                end = k + i * interval
                assert [v["operation"]["arguments"]["command"] for v in view["operations"]] == [
                    f"move_eef x={j}" for j in range(end - k + 1, end + 1)
                ]
            for f in ["initial-window.json", "first_message.txt", "harness.json"]:
                (out / g.name).mkdir(exist_ok=True)
                shutil.copyfile(g / f, out / g.name / f)
        assert (
            len(set(ids)) == 1 + max(0, (31 - k) // interval) and len(requests) == len(script) + 1
        )
        for session_id in ids:
            session_requests = [r for r in requests if r["prompt_cache_key"] == session_id]
            assert session_requests
            first = session_requests[0]
            assert [item["role"] for item in first["input"]] == ["developer", "user"]
            assert not any(
                "previous_response_id" in req or "conversation" in req for req in session_requests
            )
            if session_id != ids[0]:
                assert all("OLD_PLAN_MARK" not in json.dumps(req) for req in session_requests)
            else:
                assert any("OLD_PLAN_MARK" in json.dumps(req) for req in session_requests)
        assert result["usage"]["input_tokens"] == 42 * len(requests)
        for f in ("windows.jsonl", "model-windows.jsonl", "mcp_transcript.jsonl", "harness.json"):
            shutil.copyfile(root / f, out / f)
        with gzip.open(out / "requests.jsonl.gz", "wt") as stream:
            for r in requests:
                stream.write(json.dumps(r) + "\n")
        print(interval, len(gens), len(requests), robot.n, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("binary")
    p.add_argument("out", type=Path)
    p.add_argument("interval", type=int)
    p.add_argument("--k", type=int, default=5)
    args = p.parse_args()
    exercise(args.binary, args.out, args.interval, args.k)
