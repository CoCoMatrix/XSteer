"""The three tools a frontier model gets in an end-to-end episode: `robot`, `shell`, `view_images`.

The tool layer follows the LEAF benchmark's agent interface (lffbench, MIT; scripts/api_player.py,
scripts/tool_gateway.py): the same tool names and semantics, with a tool-call budget per episode.

- `robot` forwards one robot command to the episode's robot server (xsteer/agents/robot_http.py);
- `shell` runs bash in the episode workspace inside a user namespace: no network, only the
  workspace, /usr, /opt and /etc are visible (the repository, data, credentials and other runs are
  hidden), 60 s per call, python3 with numpy / scipy / Pillow;
- `view_images` returns workspace images (.jpg / .png) as image content.

Every call of any tool counts against `max_tool_calls`; when the last one returns, the episode is
finished automatically and the reply says so. Standard library only, so the MCP server can run
under any Python 3.10+.
"""

from __future__ import annotations

import base64
import json
import os
import shlex
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from xsteer.agents.iterate_memory import OPERATIONS

SHELL_TIMEOUT_S = 60
SHELL_MAX_CHARS = 12000
MAX_IMAGES_PER_CALL = 8
MAX_IMAGE_BYTES = 8 * 2**20
TOOL_CALLS_PER_COMMAND = 2.5  # default tool-call budget = 2.5 x the robot-command budget
SANDBOX_PATH = "/opt/conda/bin:/usr/local/bin:/usr/bin:/bin"
SANDBOX_MOUNT = "/run/xsteer_ws"
HIDDEN_DIRS = ("/mnt", "/root", "/home", "/tmp", "/var/tmp", "/dev/shm", "/proc")

ROBOT_TOOL = {
    "name": "robot",
    "description": (
        "Run one robot command. `command` is exactly one of the robot commands in the "
        "instructions, e.g. `status` or `move_eef arm=left z=0.95 gripper=open`. Returns the "
        "command's JSON report, including the paths of the new observation files."
    ),
    "parameters": {
        "type": "object",
        "properties": {"command": {"type": "string", "description": "one robot command"}},
        "required": ["command"],
        "additionalProperties": False,
    },
}
SHELL_TOOL = {
    "name": "shell",
    "description": (
        "Run a shell command (bash) in your workspace directory, e.g. `ls obs` or "
        "`python3 analyse.py`. python3 has numpy, scipy and Pillow. No network; programs "
        f"cannot control the robot. Time limit {SHELL_TIMEOUT_S} s per call. Returns the exit "
        "code and the combined stdout/stderr (long output is truncated in the middle)."
    ),
    "parameters": {
        "type": "object",
        "properties": {"command": {"type": "string", "description": "the bash command"}},
        "required": ["command"],
        "additionalProperties": False,
    },
}
VIEW_TOOL = {
    "name": "view_images",
    "description": (
        "Look at image files in your workspace (.jpg / .jpeg / .png), e.g. "
        "obs/s00012_move_eef_head.jpg or an image you made yourself; paths are relative to the "
        f"workspace. At most {MAX_IMAGES_PER_CALL} per call. The images are attached right after "
        "this call."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "paths": {
                "type": "array",
                "items": {"type": "string"},
                "description": "image paths to view",
            }
        },
        "required": ["paths"],
        "additionalProperties": False,
    },
}
TOOLS = [ROBOT_TOOL, SHELL_TOOL, VIEW_TOOL]

PREAMBLE = (
    "You control the robot described below and work in the workspace described below. Tools: "
    "`robot` runs one robot command per call (the argument is exactly a command from the "
    "instructions, e.g. `status`); `shell` runs a shell command in your workspace; `view_images` "
    "shows you image files from the workspace. When a robot command tells you to stop or that the "
    "episode is over, stop calling tools and reply with a short report: what you did (key commands "
    "and parameter values), what you observed, and how you changed your approach.\n\n"
)


def first_message(readme: str) -> str:
    return PREAMBLE + readme


def mcp_tool_list() -> list[dict[str, Any]]:
    return [
        {"name": t["name"], "description": t["description"], "inputSchema": t["parameters"]}
        for t in TOOLS
    ]


def default_tool_budget(max_commands: int) -> int:
    return int(round(TOOL_CALLS_PER_COMMAND * max_commands))


class RobotClient:
    """HTTP client of one robot server (xsteer/agents/robot_http.py)."""

    def __init__(self, url: str, token: str | None = None, timeout_s: float = 900.0):
        self.url, self.token, self.timeout_s = url.rstrip("/"), token, timeout_s

    def _request(self, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(self.url + path, data=data)
        if data is not None:
            request.add_header("Content-Type", "application/json")
        if self.token:
            request.add_header("Authorization", f"Bearer {self.token}")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as err:
            return json.loads(err.read() or b"{}") or {"ok": False, "error": str(err)}

    def command(self, command: str) -> dict[str, Any]:
        return self._request("/robot", {"command": command})

    def health(self) -> dict[str, Any]:
        return self._request("/health")

    def readme(self) -> str:
        return str(self._request("/readme").get("text", ""))


def run_shell(workspace: str | os.PathLike, command: str) -> tuple[int, str]:
    """Run `command` in the workspace sandbox; returns (exit code, output)."""
    inner = (
        "mount -t tmpfs -o size=8m tmpfs /run && "
        f'mkdir -p {SANDBOX_MOUNT} && mount --bind "$1" {SANDBOX_MOUNT} && '
        + " && ".join(
            f"{{ [ ! -d {d} ] || mount -t tmpfs -o size=64m tmpfs {d}; }}" for d in HIDDEN_DIRS
        )
        + f" && cd {SANDBOX_MOUNT} && exec /usr/sbin/capsh --drop=all --caps= "
        f"--shell=/usr/bin/env -- -i HOME={SANDBOX_MOUNT} PATH={SANDBOX_PATH} "
        f'LANG=C.UTF-8 MPLBACKEND=Agg timeout -k 5 {SHELL_TIMEOUT_S} bash -c "$2"'
    )
    argv = [
        # setpriv's libcap-ng reads /proc/<pid>/status. Set the inherited flag
        # before unshare; drop the new namespace's capabilities after the mounts.
        "setpriv",
        "--no-new-privs",
        "unshare",
        "--user",
        "--map-root-user",
        "--net",
        "--mount",
        "--pid",
        "--fork",
        "--",
        "bash",
        "-c",
        inner,
        "sandbox",
        str(Path(workspace).resolve()),
        command,
    ]
    try:
        done = subprocess.run(
            argv,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=SHELL_TIMEOUT_S + 30,
        )
        code, out = done.returncode, done.stdout.decode("utf-8", "replace")
    except subprocess.TimeoutExpired as err:
        code, out = 124, (err.stdout or b"").decode("utf-8", "replace")
    if code == 124:
        out += f"\n[killed: time limit of {SHELL_TIMEOUT_S} s]"
    if len(out) > SHELL_MAX_CHARS:
        half = SHELL_MAX_CHARS // 2
        cut = len(out) - SHELL_MAX_CHARS
        out = out[:half] + f"\n[... {cut} characters truncated ...]\n" + out[-half:]
    return code, out


def workspace_image(workspace: str | os.PathLike, rel: Any) -> Path | None:
    """Resolve a model-given image path inside the workspace; None if it is not allowed."""
    if not isinstance(rel, str) or not rel or rel.startswith("/"):
        return None
    root = Path(workspace).resolve()
    full = (root / rel).resolve()
    if root not in full.parents or not full.is_file():
        return None
    if (
        full.suffix.lower() not in (".jpg", ".jpeg", ".png")
        or full.stat().st_size > MAX_IMAGE_BYTES
    ):
        return None
    return full


def information_request(name, args):
    """Queries, image reads and computations share the independent information quota."""
    if name != "robot":
        return True
    command = args.get("command")
    if not isinstance(command, str):
        return True
    try:
        parts = shlex.split(command)
    except ValueError:
        parts = command.split(maxsplit=1)
    return not parts or (
        parts[0] not in OPERATIONS and parts[0] not in ("finish", "give_up", "done")
    )


class ToolCore:
    """The three tools on one robot server, with the episode's tool-call budget."""

    def __init__(
        self,
        robot: RobotClient,
        workspace: str | os.PathLike,
        max_tool_calls: int | None = None,
        log_path: str | os.PathLike | None = None,
        *,
        max_information_calls: int | None = None,
    ):
        self.robot, self.workspace = robot, Path(workspace)
        if max_tool_calls is None:
            max_tool_calls = default_tool_budget(int(robot.health().get("max_commands") or 80))
        self.max_tool_calls = max_tool_calls
        self.max_information_calls = max_information_calls
        if max_information_calls is not None and not 0 < max_information_calls < max_tool_calls:
            raise ValueError(
                "information quota must be positive and below the emergency tool limit"
            )
        self.information_calls = 0
        self.information_refusals = 0
        self.log_path = Path(log_path) if log_path else None
        self.calls = 0
        self.finished = False
        if self.log_path is not None and self.log_path.exists():  # a restarted MCP server
            for line in self.log_path.read_text().splitlines():
                record = json.loads(line)
                if record.get("ev") == "tool":
                    self.calls = max(self.calls, record.get("calls", 0))
                    self.information_calls = max(
                        self.information_calls, record.get("information_calls", 0)
                    )
                    self.information_refusals = max(
                        self.information_refusals, record.get("information_refusals", 0)
                    )
                    self.finished = self.finished or record.get("finished", False)

    def call(self, name: str, args: dict[str, Any]) -> tuple[list[dict[str, Any]], bool]:
        """-> (MCP content list, is_error)"""
        started = time.time()
        if self.calls >= self.max_tool_calls or self.finished:
            content = [_text("The episode is over. Stop now and report.")]
            self._log(name, args, content, True, started)
            return content, True
        self.calls += 1
        query = self.max_information_calls is not None and information_request(name, args)
        denied = query and self.information_calls >= self.max_information_calls
        if query and not denied:
            self.information_calls += 1
        if denied:
            self.information_refusals += 1
            content = [
                _text(
                    "Information-call budget exhausted. Robot movements and finish remain available."
                )
            ]
            error = True
        elif name == "robot":
            content, error = self._robot(args)
        elif name == "shell":
            content, error = self._shell(args)
        elif name == "view_images":
            content, error = self._view(args)
        else:
            content, error = [_text(f"unknown tool {name!r}")], True
        if query and not denied and self.information_calls == self.max_information_calls:
            content.append(
                _text(
                    "This used the last information call. Robot movements and finish remain available."
                )
            )
        if self.calls >= self.max_tool_calls and not self.finished:
            reply = self.robot.command('finish reason="tool-call budget used up (automatic)"')
            self.finished = True
            content.append(
                _text(
                    f"The budget of {self.max_tool_calls} tool calls is used up; the episode is "
                    "over. Stop now and report. " + json.dumps(reply)
                )
            )
        self._log(name, args, content, error, started)
        return content, error

    def _robot(self, args: dict[str, Any]) -> tuple[list[dict[str, Any]], bool]:
        command = args.get("command")
        if not isinstance(command, str) or not command.strip():
            return [_text("give one robot command, e.g. `status`")], True
        reply = self.robot.command(command)
        if reply.get("episode_over") or (reply.get("episode_ended") or {}).get("episode_over"):
            self.finished = True
        if "finished" in reply and reply["finished"]:
            self.finished = True
        return [_text(json.dumps(reply, indent=1))], not reply.get("ok", True)

    def _shell(self, args: dict[str, Any]) -> tuple[list[dict[str, Any]], bool]:
        command = args.get("command")
        if not isinstance(command, str) or not command.strip():
            return [_text("give a bash command")], True
        code, out = run_shell(self.workspace, command)
        return [_text(f"exit code {code}\n{out}")], code != 0

    def image_path(self, rel):
        return workspace_image(self.workspace, rel)

    def _view(self, args: dict[str, Any]) -> tuple[list[dict[str, Any]], bool]:
        paths = args.get("paths")
        if isinstance(paths, str):
            paths = [paths]
        if not isinstance(paths, list) or not paths:
            return [_text("give a list of image paths")], True
        if len(paths) > MAX_IMAGES_PER_CALL:
            return [_text(f"at most {MAX_IMAGES_PER_CALL} images per call")], True
        content, missing = [], []
        for rel in paths:
            full = self.image_path(rel)
            if full is None:
                missing.append(rel)
                continue
            mime = "image/png" if full.suffix.lower() == ".png" else "image/jpeg"
            content.append(_text(str(rel)))
            content.append(
                {
                    "type": "image",
                    "mimeType": mime,
                    "data": base64.b64encode(full.read_bytes()).decode(),
                }
            )
        if missing:
            content.insert(0, _text(f"not found or not an allowed image: {missing}"))
        return content, not any(c["type"] == "image" for c in content)

    def _log(self, name, args, content, error, started) -> None:
        if self.log_path is None:
            return
        record = {
            "ev": "tool",
            "t": started,
            "dt": round(time.time() - started, 3),
            "name": name,
            "arguments": args,
            "is_error": error,
            "output": [c["text"] for c in content if c["type"] == "text"],
            "images": sum(1 for c in content if c["type"] == "image"),
            "calls": self.calls,
            "finished": self.finished,
        }
        if self.max_information_calls is not None:
            record.update(
                information_calls=self.information_calls,
                information_refusals=self.information_refusals,
                max_information_calls=self.max_information_calls,
            )
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def _text(text: str) -> dict[str, Any]:
    return {"type": "text", "text": text}
