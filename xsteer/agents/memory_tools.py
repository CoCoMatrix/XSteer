"""Normal MCP tools, scoped to a single public projection and private scratch."""

import json
import subprocess
import tempfile
from pathlib import Path

from xsteer.agents.e2e_tools import ToolCore, workspace_image
from xsteer.agents.iterate_memory import public_call, save_returned_images


def prepare_scratch(public, scratch):
    scratch.mkdir(mode=0o700)
    for name in ("obs", "current", "history"):
        if (public / name).is_dir():
            (scratch / name).mkdir()
    (scratch / "README.md").touch()


def scoped_shell(public, scratch, command):
    driver = Path(__file__).with_name("memory_shell.sh")
    with tempfile.TemporaryDirectory() as jail:
        argv = [
            "/usr/bin/setpriv",
            "--no-new-privs",
            "/usr/bin/unshare",
            "--user",
            "--map-root-user",
            "--mount",
            "--net",
            "--pid",
            "--ipc",
            "--fork",
            "--kill-child",
            "--",
            "/usr/bin/bash",
            str(driver),
            jail,
            str(public.resolve()),
            str(scratch.resolve()),
            command,
        ]
        try:
            run = subprocess.run(
                argv,
                env={"PATH": "/usr/sbin:/usr/bin:/sbin:/bin", "LC_ALL": "C"},
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=90,
            )
            code, output = run.returncode, run.stdout.decode(errors="replace")
        except subprocess.TimeoutExpired:
            return 124, "shell timed out"
    # Leave room for the catalog's 10 kB tool-result limit, including UTF-8.
    if len(output.encode()) > 8000:
        size = len(output)
        half = 900
        output = (
            output[:half]
            + f"\n[truncated {size - 2 * half} characters; read a smaller range]\n"
            + output[-half:]
        )
    return code, output


class MemoryTools(ToolCore):
    def __init__(self, *args, scratch, **kwargs):
        super().__init__(*args, **kwargs)
        self.scratch = scratch

    def _shell(self, args):
        command = args.get("command")
        if not isinstance(command, str) or not command.strip():
            return [{"type": "text", "text": "expected shell command"}], True
        code, output = scoped_shell(self.workspace, self.scratch, command)
        return [{"type": "text", "text": f"exit code {code}\n{output}"}], code != 0

    def image_path(self, rel):
        return workspace_image(self.workspace, rel) or workspace_image(self.scratch, rel)

    def _log(self, name, args, content, error, started):
        super()._log(name, args, content, error, started)
        row = dict(
            name=name,
            arguments=args,
            output=[x["text"] for x in content if x["type"] == "text"],
            images=sum(x["type"] == "image" for x in content),
            is_error=error,
        )
        row = public_call(row)
        row["returned_images"] = save_returned_images(
            self.workspace / "current", self.calls, content
        )
        with (self.workspace / "current/public_calls.jsonl").open("a") as out:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
