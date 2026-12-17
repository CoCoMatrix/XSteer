"""Run a frontier model inside Claude Code or Codex, with only the benchmark's MCP tools.

Follows the LEAF benchmark's CLI adapters (lffbench/harnesses/{claude_code,codex}.py, MIT):

- every run gets a one-time HOME / config directory, an empty working directory and an
  environment that is exactly a whitelist (no user config, memory, CLAUDE.md / AGENTS.md,
  plugins or skills reach the model);
- the CLI's own tools are switched off; the model sees only the MCP tools `robot`, `shell` and
  `view_images` (scripts/e2e_mcp_server.py);
- authentication is a subscription (Claude: the long-lived token of `claude setup-token`;
  Codex: the ChatGPT login in ~/.codex/auth.json) or an API key;
- the CLI version, auth mode, model, effort, token usage and (Claude Code) cost are recorded.

Not ported from LEAF (yet): the process jail for the CLI itself and the launch pins (a hash of
the CLI's first request); the agent's `shell` is sandboxed in e2e_tools.run_shell.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
import signal
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

MCP_NAME = "xsteer"
TOOL_NAMES = ("robot", "shell", "view_images")
CLAUDE_TOOLS = [f"mcp__{MCP_NAME}__{name}" for name in TOOL_NAMES]
STATE_ROOT = Path(os.environ.get("XSTEER_E2E_STATE", "/tmp/xsteer_e2e_state"))
PROXY_VARS = ("HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY", "https_proxy", "http_proxy", "no_proxy")
CLAUDE_TOKEN_FILE = Path(
    os.environ.get("XSTEER_CLAUDE_OAUTH_FILE", Path.home() / ".config/xsteer/claude_oauth_token")
)
CODEX_SOURCE_HOME = Path(os.environ.get("XSTEER_CODEX_AUTH_HOME", Path.home() / ".codex"))
CODEX_AUTH_LOCK = STATE_ROOT / ".codex_auth.lock"
# LEAF's "generic" Codex model catalog (MIT), measured with codex-cli 0.163.0.
CODEX_CATALOG = Path(__file__).parent / "codex_catalogs" / "generic_leaf_0.163.0.json"

# Codex features that add tools or context beyond our MCP server (checked against
# `codex features list` of codex-cli 0.172.0; names that a version lacks are skipped).
CODEX_DISABLE = [
    "shell_tool",
    "unified_exec",
    "view_image",
    "multi_agent",
    "apps",
    "browser_use",
    "browser_use_external",
    "computer_use",
    "image_generation",
    "plugins",
    "hooks",
    "skill_search",
    "tool_suggest",
    "goals",
    "sleep_tool",
    "in_app_browser",
    "realtime_conversation",
    "skill_mcp_dependency_install",
    "code_mode_host",
    "memories",
    "tool_search_always_defer_mcp_tools",
    "remote_plugin",
    "workspace_dependencies",
]


class HarnessError(RuntimeError):
    pass


@dataclass
class CLIRun:
    harness: str  # "claude_code" or "codex"
    model: str
    effort: str
    auth: str  # claude_code: "oauth" | "apikey"; codex: "chatgpt" | "apikey"
    mcp_command: list[str]  # argv of scripts/e2e_mcp_server.py for this episode
    first_message: str
    log_dir: Path
    timeout_s: float = 3600.0
    max_budget_usd: float | None = None
    env_extra: dict[str, str] = field(default_factory=dict)
    retire_signal: Any = None  # evaluator event, only for short-memory generations


def node_path() -> str:
    node = shutil.which("node")
    return str(Path(node).parent) if node else ""


def base_path() -> str:
    return ":".join(p for p in (node_path(), "/usr/local/bin", "/usr/bin", "/bin") if p)


def claude_bin() -> str:
    return os.environ.get("XSTEER_CLAUDE_BIN") or shutil.which("claude") or "claude"


def codex_bin() -> str:
    return os.environ.get("XSTEER_CODEX_BIN") or shutil.which("codex") or "codex"


def cli_version(binary: str) -> str:
    try:
        out = subprocess.run(
            [binary, "--version"],
            capture_output=True,
            text=True,
            timeout=60,
            env={"PATH": base_path(), "HOME": tempfile.gettempdir()},
        )
        return out.stdout.strip() or out.stderr.strip()
    except (OSError, subprocess.TimeoutExpired) as err:
        return f"unknown ({err})"


def _state_dirs() -> dict[str, Path]:
    STATE_ROOT.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="run-", dir=STATE_ROOT))
    dirs = {"root": root}
    for name in ("home", "config", "tmp", "work"):
        dirs[name] = root / name
        dirs[name].mkdir()
    return dirs


def _base_env(dirs: dict[str, Path]) -> dict[str, str]:
    env = {
        "PATH": base_path(),
        "HOME": str(dirs["home"]),
        "TMPDIR": str(dirs["tmp"]),
        "LANG": "C.UTF-8",
    }
    env.update({k: os.environ[k] for k in PROXY_VARS if k in os.environ})
    return env


# ---------------------------------------------------------------------- Claude Code


def claude_auth_env(auth: str) -> dict[str, str]:
    if auth == "oauth":
        token = os.environ.get("XSTEER_CLAUDE_OAUTH_TOKEN")
        if not token and CLAUDE_TOKEN_FILE.exists():
            token = CLAUDE_TOKEN_FILE.read_text().strip()
        if not token:
            raise HarnessError(
                "no Claude subscription token: run `claude setup-token` and save the token in "
                f"{CLAUDE_TOKEN_FILE} (chmod 600) or export XSTEER_CLAUDE_OAUTH_TOKEN"
            )
        return {"CLAUDE_CODE_OAUTH_TOKEN": token}
    if auth == "apikey":
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise HarnessError("ANTHROPIC_API_KEY is not set")
        env = {"ANTHROPIC_API_KEY": os.environ["ANTHROPIC_API_KEY"]}
        if os.environ.get("XSTEER_ANTHROPIC_BASE_URL"):
            env["ANTHROPIC_BASE_URL"] = os.environ["XSTEER_ANTHROPIC_BASE_URL"]
        return env
    raise HarnessError(f"claude_code auth must be oauth or apikey, not {auth!r}")


def claude_command(run: CLIRun, dirs: dict[str, Path]) -> tuple[list[str], dict[str, str]]:
    # No MCP command: a plain text exchange (e.g. the orientation quiz), with no tools at all.
    tools: list[str] = []
    if run.mcp_command:
        mcp = {
            "mcpServers": {
                MCP_NAME: {
                    "type": "stdio",
                    "command": run.mcp_command[0],
                    "args": run.mcp_command[1:],
                    "env": {"PATH": base_path()},
                }
            }
        }
        mcp_path = dirs["root"] / "mcp.json"
        mcp_path.write_text(json.dumps(mcp))
        tools = ["--mcp-config", str(mcp_path), "--allowedTools", ",".join(CLAUDE_TOOLS)]
    argv = [
        claude_bin(),
        "-p",
        run.first_message,
        "--tools",
        "",
        "--strict-mcp-config",
        *tools,
        "--permission-mode",
        "dontAsk",
        "--disable-slash-commands",
        "--output-format",
        "stream-json",
        "--verbose",
        "--model",
        run.model,
        "--effort",
        run.effort,
    ]
    if run.max_budget_usd:
        argv += ["--max-budget-usd", str(run.max_budget_usd)]
    env = _base_env(dirs) | {
        "CLAUDE_CONFIG_DIR": str(dirs["config"]),
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        "DISABLE_AUTOUPDATER": "1",
        "DISABLE_TELEMETRY": "1",
        "DISABLE_ERROR_REPORTING": "1",
        "MCP_TIMEOUT": "60000",
        "MCP_TOOL_TIMEOUT": "900000",
        # A flagged request ends as a refusal instead of silently switching models.
        "CLAUDE_CODE_DISABLE_REFUSAL_FALLBACK": "1",
    }
    env |= claude_auth_env(run.auth) | run.env_extra
    return argv, env


def parse_claude_stream(path: Path) -> dict[str, Any]:
    summary: dict[str, Any] = {"tools_offered": None, "model_reported": None}
    for line in path.read_text(errors="replace").splitlines():
        if not line.startswith("{"):
            continue
        event = json.loads(line)
        if event.get("type") == "system" and event.get("subtype") == "init":
            summary["tools_offered"] = event.get("tools")
            summary["model_reported"] = event.get("model")
            summary["cli_session_id"] = event.get("session_id")
        elif event.get("type") == "result":
            if event.get("api_error") or event.get("api_error_status"):
                # The provider refused the request (usage limit, rate limit, overload): an
                # infrastructure failure, not the model's behaviour.
                summary["infra_error"] = (
                    f"{event.get('api_error') or event.get('api_error_type')} "
                    f"({event.get('api_error_status')}): {(event.get('result') or '')[:200]}"
                )
            summary.update(
                result_subtype=event.get("subtype"),
                is_error=event.get("is_error"),
                num_turns=event.get("num_turns"),
                usd=event.get("total_cost_usd"),
                usage=event.get("usage"),
                final_text=(event.get("result") or "")[:4000],
            )
    return summary


# ---------------------------------------------------------------------- Codex


def _toml(value: str) -> str:
    return json.dumps(value)


def codex_features() -> set[str]:
    try:
        out = subprocess.run(
            [codex_bin(), "features", "list"],
            capture_output=True,
            text=True,
            timeout=60,
            env={"PATH": base_path(), "HOME": tempfile.gettempdir()},
        )
    except (OSError, subprocess.TimeoutExpired):
        return set()
    return {line.split()[0] for line in out.stdout.splitlines() if line.strip()}


def _install_codex_catalog(codex_home: Path, run: CLIRun) -> Path:
    """One shared ("generic") catalog entry for every model: Codex's generic prompt and plain
    function tools, no code mode or per-model tool set (LEAF's main-table configuration)."""
    source = json.loads(CODEX_CATALOG.read_text())
    entry = dict(source["entry"], slug=run.model, display_name=run.model)
    levels = [dict(level) for level in entry.get("supported_reasoning_levels") or []]
    if run.effort not in [level.get("effort") for level in levels]:
        levels.append({"effort": run.effort, "description": run.effort})
    entry["supported_reasoning_levels"] = levels
    path = codex_home / "xsteer_model_catalog.json"
    path.write_text(json.dumps({"models": [entry]}))
    return path


def codex_command(run: CLIRun, dirs: dict[str, Path]) -> tuple[list[str], dict[str, str]]:
    codex_home = dirs["config"]
    env = _base_env(dirs) | {"CODEX_HOME": str(codex_home)}
    if run.auth == "chatgpt":
        source = CODEX_SOURCE_HOME / "auth.json"
        if not source.exists():
            raise HarnessError(f"no ChatGPT login in {source}: run `codex login`")
        shutil.copy2(source, codex_home / "auth.json")
        os.chmod(codex_home / "auth.json", 0o600)
        # Compare against this session's starting copy when parallel sessions exit.
        (dirs["root"] / "login-source.sha256").write_text(
            hashlib.sha256((codex_home / "auth.json").read_bytes()).hexdigest()
        )
    elif run.auth == "apikey":
        if not os.environ.get("OPENAI_API_KEY"):
            raise HarnessError("OPENAI_API_KEY is not set")
        env["OPENAI_API_KEY"] = os.environ["OPENAI_API_KEY"]
    else:
        raise HarnessError(f"codex auth must be chatgpt or apikey, not {run.auth!r}")
    known = codex_features()
    config = [
        "model_reasoning_effort=" + _toml(run.effort),
        "project_doc_max_bytes=0",
        "include_permissions_instructions=false",
        "include_environment_context=false",
        "include_collaboration_mode_instructions=false",
        "skills.include_instructions=false",
        "skills.bundled.enabled=false",
        'web_search="disabled"',
        "model_catalog_json=" + _toml(str(_install_codex_catalog(codex_home, run))),
    ]
    if run.mcp_command:  # without one: a plain text exchange (e.g. the orientation quiz)
        mcp_args = "[" + ",".join(_toml(a) for a in run.mcp_command[1:]) + "]"
        config += [
            f"mcp_servers.{MCP_NAME}.command=" + _toml(run.mcp_command[0]),
            f"mcp_servers.{MCP_NAME}.args=" + mcp_args,
            f"mcp_servers.{MCP_NAME}.env={{PATH={_toml(base_path())}}}",
            f"mcp_servers.{MCP_NAME}.enabled_tools=["
            + ",".join(_toml(t) for t in TOOL_NAMES)
            + "]",
            f'mcp_servers.{MCP_NAME}.default_tools_approval_mode="approve"',
            f"mcp_servers.{MCP_NAME}.required=true",
            f"mcp_servers.{MCP_NAME}.startup_timeout_sec=60",
            f"mcp_servers.{MCP_NAME}.tool_timeout_sec=900",
        ]
    if os.environ.get("XSTEER_OPENAI_BASE_URL"):  # e.g. a local fake server for self-checks
        config += [
            'model_provider="xsteer"',
            'model_providers.xsteer.name="xsteer"',
            "model_providers.xsteer.base_url=" + _toml(os.environ["XSTEER_OPENAI_BASE_URL"]),
            'model_providers.xsteer.wire_api="responses"',
            'model_providers.xsteer.env_key="OPENAI_API_KEY"',
        ]
    argv = [
        codex_bin(),
        "exec",
        "--json",
        "--skip-git-repo-check",
        "--ignore-user-config",
        "--ignore-rules",
        "-s",
        "read-only",
        "-m",
        run.model,
    ]
    for feature in CODEX_DISABLE:
        if not known or feature in known:
            argv += ["--disable", feature]
    for item in config:
        argv += ["-c", item]
    return argv + [run.first_message], env | run.env_extra


def codex_write_back(dirs: dict[str, Path]) -> str | None:
    """If the run refreshed its copy of the ChatGPT login, write it back (refresh tokens rotate)."""
    copy, source = dirs["config"] / "auth.json", CODEX_SOURCE_HOME / "auth.json"
    if not copy.exists() or not source.exists():
        return None
    original = (dirs["root"] / "login-source.sha256").read_text()
    if hashlib.sha256(copy.read_bytes()).hexdigest() == original:
        return None
    CODEX_AUTH_LOCK.parent.mkdir(parents=True, exist_ok=True)
    with CODEX_AUTH_LOCK.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if hashlib.sha256(source.read_bytes()).hexdigest() != original:
            return "login refreshed by the run, but the source changed meanwhile: not written back"
        tmp = source.with_suffix(".json.tmp")
        shutil.copy2(copy, tmp)
        os.chmod(tmp, 0o600)
        tmp.replace(source)
    return "the run refreshed the ChatGPT login; written back to the source"


def parse_codex_stream(path: Path) -> dict[str, Any]:
    usage = {"input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 0}
    summary: dict[str, Any] = {"usage": usage, "tool_calls": 0, "errors": []}
    for line in path.read_text(errors="replace").splitlines(keepends=True):
        if not line.startswith("{"):
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            if not line.endswith("\n"):  # process retired during its last stdout write
                break
            raise
        kind = event.get("type")
        if kind == "turn.completed":
            for key in usage:
                usage[key] += int((event.get("usage") or {}).get(key) or 0)
        elif kind in ("item.completed", "item.started"):
            item = event.get("item") or {}
            if kind == "item.completed" and item.get("type") == "mcp_tool_call":
                summary["tool_calls"] += 1
            if kind == "item.completed" and item.get("type") == "agent_message":
                summary["final_text"] = (item.get("text") or "")[:4000]
        elif kind in ("error", "turn.failed"):
            summary["errors"].append(event)
            text = json.dumps(event).lower()
            if kind == "turn.failed" or any(
                k in text for k in ("rate limit", "usage limit", "quota", "429", "overloaded")
            ):
                if kind == "turn.failed" or "limit" in text or "quota" in text:
                    summary["infra_error"] = json.dumps(event)[:300]
        elif kind == "thread.started":
            summary["cli_session_id"] = event.get("thread_id")
    return summary


# ---------------------------------------------------------------------- run


def _memory_usage(dirs, record, log_dir):
    """Read usage from completed Responses, even if a Codex turn was retired."""
    thread = record.get("cli_session_id")
    if not thread:
        return
    receipts = []
    mcp_calls = set()
    returned = 0
    for path in dirs["config"].glob(f"sessions/**/*-{thread}.jsonl"):
        with path.open() as stream:
            for line in stream:
                if not line.endswith("\n"):
                    break
                row = json.loads(line)
                item = row.get("payload", {})
                if row["type"] == "response_item":
                    if (
                        item.get("type") == "function_call"
                        and item.get("namespace") == "mcp__xsteer"
                    ):
                        mcp_calls.add(item["call_id"])
                    elif (
                        item.get("type") == "function_call_output" and item["call_id"] in mcp_calls
                    ):
                        returned += 1
                if row["type"] == "token_usage_record":
                    receipts.append(
                        dict(
                            response_id=item.get("response_id"),
                            completed_calls=returned,
                            timestamp=row.get("timestamp"),
                            usage=item["usage"],
                        )
                    )
    if receipts:
        record["usage"] = {
            key: sum(r["usage"].get(key, 0) for r in receipts) for key in record["usage"]
        }
    record["usage_receipts"] = len(receipts)
    (log_dir / "request-usage.json").write_text(json.dumps(receipts))


def run_cli(run: CLIRun) -> dict[str, Any]:
    """Run the CLI to completion; returns the harness record (also written to harness.json)."""
    run.log_dir.mkdir(parents=True, exist_ok=True)
    dirs = _state_dirs()
    if run.harness == "claude_code":
        argv, env = claude_command(run, dirs)
        binary, stream = argv[0], run.log_dir / "claude_stream.jsonl"
    elif run.harness == "codex":
        argv, env = codex_command(run, dirs)
        binary, stream = argv[0], run.log_dir / "codex_stream.jsonl"
    else:
        raise HarnessError(f"harness must be claude_code or codex, not {run.harness!r}")
    record: dict[str, Any] = {
        "harness": run.harness,
        "cli_version": cli_version(binary),
        "model": run.model,
        "effort": run.effort,
        "auth": run.auth,
        "env_keys": sorted(env),
        "argv": [a if a != run.first_message else "<first message>" for a in argv],
    }
    (run.log_dir / "first_message.txt").write_text(run.first_message)
    started = time.monotonic()
    with stream.open("w") as out, (run.log_dir / f"{run.harness}_stderr.txt").open("w") as err:
        try:
            if run.retire_signal is None:
                done = subprocess.run(
                    argv,
                    env=env,
                    cwd=dirs["work"],
                    stdin=subprocess.DEVNULL,
                    stdout=out,
                    stderr=err,
                    timeout=run.timeout_s,
                )
                record["exit_code"] = done.returncode
            else:
                with subprocess.Popen(
                    argv,
                    env=env,
                    cwd=dirs["work"],
                    stdin=subprocess.DEVNULL,
                    stdout=out,
                    stderr=err,
                    start_new_session=True,
                ) as child:
                    try:
                        while child.poll() is None:
                            if "cli_start_to_thread_s" not in record and stream.stat().st_size:
                                with stream.open() as initial:
                                    if '"thread.started"' in initial.readline():
                                        record["cli_start_to_thread_s"] = time.monotonic() - started
                            if run.retire_signal.wait(0.025):
                                record["memory_retired"] = True
                                break
                            if time.monotonic() - started >= run.timeout_s:
                                raise subprocess.TimeoutExpired(argv[0], run.timeout_s)
                    finally:
                        if child.poll() is None:
                            try:
                                os.killpg(child.pid, signal.SIGKILL)
                            except ProcessLookupError:
                                pass
                        record["exit_code"] = child.wait()
        except subprocess.TimeoutExpired:
            record["exit_code"] = None
            record["timed_out"] = True
    record["wall_s"] = round(time.monotonic() - started, 1)
    parse = parse_claude_stream if run.harness == "claude_code" else parse_codex_stream
    record.update(parse(stream))
    if (
        not record.get("timed_out")
        and "infra_error" not in record
        and not any(
            line.startswith("{") for line in stream.read_text(errors="replace").splitlines()
        )
    ):
        # The CLI never got going (missing binary, broken launcher, bad auth): nothing the model
        # did, so a batch retries the episode instead of counting it as a failure.
        stderr = (run.log_dir / f"{run.harness}_stderr.txt").read_text(errors="replace")
        record["infra_error"] = (
            f"the CLI produced no events (exit {record.get('exit_code')}): {stderr.strip()[:200]}"
        )
    if run.harness == "codex" and (
        run.retire_signal is not None or (run.log_dir / "memory.json").is_file()
    ):
        _memory_usage(dirs, record, run.log_dir)
    if run.harness == "codex" and run.auth == "chatgpt":
        record["auth_write_back"] = codex_write_back(dirs)
    shutil.rmtree(dirs["root"], ignore_errors=True)  # credentials copies live here
    (run.log_dir / "harness.json").write_text(json.dumps(record, indent=1))
    return record
