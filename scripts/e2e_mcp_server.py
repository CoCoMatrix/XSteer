"""MCP server (stdio) that gives a CLI agent (Claude Code, Codex) the episode's three tools.

    python scripts/e2e_mcp_server.py --robot-url http://127.0.0.1:PORT --token-file F \
        --workspace WS --log LOG/mcp_transcript.jsonl [--max-tool-calls N]
    python scripts/e2e_mcp_server.py --schema-only      (tool list only, every call fails)

The tools are xsteer/agents/e2e_tools.py's ToolCore (`robot`, `shell`, `view_images`), the same
ones our API driver uses, so a CLI harness and the API loop see the same README, tools and limits.
Only JSON-RPC goes to stdout. Structure follows LEAF's scripts/mcp_robot_server.py (MIT).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from xsteer.agents.e2e_tools import RobotClient, ToolCore, mcp_tool_list  # noqa: E402

PROTOCOL_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")


class SchemaOnly:
    finished = False

    def call(self, name, args):
        return [{"type": "text", "text": "schema-only server: no robot session"}], True


def serve(core, stdin=sys.stdin, stdout=sys.stdout) -> None:
    def send(obj):
        stdout.write(json.dumps(obj) + "\n")
        stdout.flush()

    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except ValueError:
            send(
                {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}}
            )
            continue
        mid, method = message.get("id"), message.get("method")
        params = message.get("params") or {}
        if mid is None:  # a notification
            continue
        try:
            if method == "initialize":
                wanted = params.get("protocolVersion")
                result = {
                    "protocolVersion": wanted
                    if wanted in PROTOCOL_VERSIONS
                    else PROTOCOL_VERSIONS[0],
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": "xsteer-robot", "version": "1.0"},
                }
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": mcp_tool_list()}
            elif method == "tools/call":
                content, error = core.call(params.get("name"), params.get("arguments") or {})
                result = {"content": content, "isError": error}
            else:
                send(
                    {
                        "jsonrpc": "2.0",
                        "id": mid,
                        "error": {"code": -32601, "message": f"method not found: {method}"},
                    }
                )
                continue
            send({"jsonrpc": "2.0", "id": mid, "result": result})
        except Exception as err:  # keep serving; the CLI sees a JSON-RPC error
            print(traceback.format_exc(), file=sys.stderr)
            send(
                {
                    "jsonrpc": "2.0",
                    "id": mid,
                    "error": {"code": -32603, "message": f"{type(err).__name__}: {err}"},
                }
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot-url")
    parser.add_argument("--token-file", type=Path)
    parser.add_argument("--workspace", type=Path)
    parser.add_argument("--memory-scratch", type=Path)
    parser.add_argument("--log", type=Path)
    parser.add_argument("--max-tool-calls", type=int)
    parser.add_argument("--max-information-calls", type=int)
    parser.add_argument("--schema-only", action="store_true")
    parser.add_argument("--memory-bridge", type=Path)
    args = parser.parse_args(argv)
    if args.memory_bridge:
        from xsteer.agents.short_session import BridgeClient

        serve(BridgeClient(args.memory_bridge))
        return 0
    if args.schema_only:
        serve(SchemaOnly())
        return 0
    if not (args.robot_url and args.workspace):
        parser.error("--robot-url and --workspace are required (or --schema-only)")
    token = args.token_file.read_text().strip() if args.token_file else None
    core_args = (RobotClient(args.robot_url, token), args.workspace, args.max_tool_calls, args.log)
    if args.memory_scratch:
        from xsteer.agents.memory_tools import MemoryTools

        core = MemoryTools(
            *core_args,
            scratch=args.memory_scratch,
            max_information_calls=args.max_information_calls,
        )
    else:
        core = ToolCore(*core_args, max_information_calls=args.max_information_calls)
    if args.log:
        with args.log.open("a", encoding="utf-8") as stream:
            stream.write(
                json.dumps({"ev": "start", "t": time.time(), "max_tool_calls": core.max_tool_calls})
                + "\n"
            )
    serve(core)
    return 0


if __name__ == "__main__":
    sys.exit(main())
