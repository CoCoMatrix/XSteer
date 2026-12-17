"""Run one end-to-end episode: a frontier model in Claude Code or Codex controls the robot.

    python scripts/e2e_run.py --platform robodojo --entry robodojo-motion-push-T \
        --harness claude_code --model claude-opus-5-5 --effort high
    python scripts/e2e_run.py --platform robodojo --entry robodojo-motion-push-T \
        --harness codex --model gpt-6.2-astra --effort high

Run it in the platform's simulator environment (it starts scripts/e2e_robot_server.py with the
same Python). Steps: start the robot server for (entry, seed) -> start the CLI with only the MCP
tools of scripts/e2e_mcp_server.py -> when the CLI exits, end the episode if the model did not ->
the server appends the result to $XSTEER_OUTPUT/runs/<run_id>/results.jsonl. Per episode,
<run dir>/agent/<entry>__<seed>/ keeps the agent workspace (README, observations), the CLI's event
stream, the MCP transcript and harness.json (CLI version, auth, tokens, cost, wall time).

Authentication (see xsteer/agents/cli_harness.py): Claude Code --auth oauth uses the token of
`claude setup-token` from ~/.config/xsteer/claude_oauth_token (or XSTEER_CLAUDE_OAUTH_TOKEN);
Codex --auth chatgpt copies the login of `codex login` (~/.codex/auth.json).
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from xsteer.agents.cli_harness import CLIRun, HarnessError, run_cli  # noqa: E402
from xsteer.agents.e2e_tools import (  # noqa: E402
    RobotClient,
    default_tool_budget,
    first_message,
    run_shell,
)
from xsteer.agents.robot_http import append_result, set_aside  # noqa: E402
from xsteer.paths import run_dir  # noqa: E402

DEFAULT_AUTH = {"claude_code": "oauth", "codex": "chatgpt"}


def start_robot_server(
    args, workspace: Path, token: str, log: Path, pending: Path
) -> tuple[subprocess.Popen, dict]:
    argv = [
        sys.executable,
        str(REPO / "scripts/e2e_robot_server.py"),
        "--platform",
        args.platform,
        "--suite",
        args.suite,
        *(["--native-task", args.native_task] if args.native_task else ["--entry", args.entry]),
        "--workspace",
        str(workspace),
        "--port",
        "0",
        "--run-id",
        args.run_id,
        "--system",
        f"{args.harness}:{args.model}:{args.effort}"
        + ("" if args.orientation == "axes" else f":{args.orientation}"),
        "--orientation",
        args.orientation,
    ]
    if args.recovery_case:
        argv += [
            "--recovery-case",
            str(args.recovery_case.resolve()),
            "--history-condition",
            args.history_condition,
        ]
    if args.seed is not None:
        argv += ["--seed", str(args.seed)]
    if args.motion_scale:
        argv += ["--motion-scale", str(args.motion_scale)]
    elif args.max_steps:  # platforms without a native step limit (RoboCasa365)
        argv += ["--max-steps", str(args.max_steps)]
    if args.max_information_calls is not None:
        argv += ["--max-information-calls", str(args.max_information_calls)]
    if args.max_commands:
        argv += ["--max-commands", str(args.max_commands)]
    if args.command_scale != 1.0:
        argv += ["--command-scale", str(args.command_scale)]
    if args.max_ee_speed:
        argv += ["--max-ee-speed", str(args.max_ee_speed)]
    if args.ee_accel:
        argv += ["--ee-accel", str(args.ee_accel)]
    if args.ik_guard:
        argv += ["--ik-guard", str(args.ik_guard)]
    if args.step_slack:
        argv += ["--step-slack", str(args.step_slack)]
    if args.finish_rules:
        argv += ["--finish-rules"]
    if args.output:
        argv += ["--output", str(args.output)]
    argv += ["--defer-result", str(pending)]
    env = dict(os.environ, XSTEER_ROBOT_TOKEN=token)
    proc = subprocess.Popen(
        argv, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
    )
    ready: dict = {}
    events: list[dict] = []
    got_ready = threading.Event()

    def pump() -> None:
        with log.open("w") as stream:
            for line in proc.stdout:
                stream.write(line)
                stream.flush()
                text = line.strip()
                if text.startswith("{") and text.endswith("}"):
                    try:
                        message = json.loads(text)
                    except ValueError:
                        continue
                    events.append(message)
                    if "ready" in message:
                        ready.update(message)
                        got_ready.set()
        got_ready.set()

    threading.Thread(target=pump, daemon=True).start()
    if not got_ready.wait(args.server_timeout) or not ready:
        proc.kill()
        raise RuntimeError(f"robot server did not start; see {log}")
    ready["_events"] = events
    return proc, ready


def model_cost(harness_name: str, harness: dict, server_cost: dict) -> dict:
    """The result row's cost: the model's calls, tokens and dollars from the CLI record.

    calls = model turns (Claude Code num_turns; Codex: tool calls). Input tokens count every
    prompt token: Claude reports cache reads and writes apart from input_tokens, OpenAI
    counts cached tokens inside input_tokens. Codex reports no dollars (usd stays 0).
    wall_s stays the episode's own time from the robot server.
    """
    usage = harness.get("usage") or {}
    if harness_name == "claude_code":
        keys = ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
        calls = harness.get("num_turns")
    else:
        keys = ("input_tokens",)
        calls = harness.get("tool_calls")
    return {
        "calls": int(calls or 0),
        "input_tokens": sum(int(usage.get(key) or 0) for key in keys),
        "output_tokens": int(usage.get("output_tokens") or 0),
        "usd": float(harness.get("usd") or 0.0),
        "wall_s": float(server_cost.get("wall_s") or harness.get("wall_s") or 0.0),
    }


def stop(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.send_signal(2)  # SIGINT: serve_forever -> KeyboardInterrupt
        try:
            proc.wait(60)
        except subprocess.TimeoutExpired:
            proc.kill()


def main(argv: list[str] | None = None, *, memory_message=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--platform", required=True)
    parser.add_argument("--suite", default="dev")
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--entry")
    target.add_argument("--native-task", help="an unmodified platform task (parity runs)")
    parser.add_argument("--seed", type=int, help="default: the entry's first seed")
    parser.add_argument("--harness", choices=("claude_code", "codex"), required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--effort", default="high")
    parser.add_argument("--auth", help="claude_code: oauth | apikey; codex: chatgpt | apikey")
    parser.add_argument(
        "--motion-scale",
        type=float,
        default=2.0,
        help="control steps = scale x the task's native limit (0: native limit)",
    )
    parser.add_argument(
        "--orientation",
        choices=("axes", "rpy", "quat"),
        default="axes",
        help="gripper orientation format (xsteer/agents/orientation.py); default: axes",
    )
    parser.add_argument(
        "--max-steps", type=int, help="control steps, where the platform has no native limit"
    )
    parser.add_argument("--max-commands", type=int, help="default: scaled with the task")
    parser.add_argument(
        "--command-scale", type=float, default=1.0, help="x the task-scaled command budget"
    )
    parser.add_argument(
        "--max-ee-speed", type=float, help="m/s cap on move_eef motion (default: jump)"
    )
    parser.add_argument("--ee-accel", type=float, help="s to reach --max-ee-speed")
    parser.add_argument("--ik-guard", type=float, help="rad per control step (RoboDojo)")
    parser.add_argument("--step-slack", type=float, help="m beyond the 0.10 m move limit")
    parser.add_argument(
        "--finish-rules", action="store_true", help="state end-of-episode robot requirements"
    )
    parser.add_argument(
        "--max-information-calls", type=int, help="independent quota for non-motion tools"
    )
    parser.add_argument("--max-tool-calls", type=int, help="default: 2.5 x robot commands")
    parser.add_argument("--max-budget-usd", type=float, help="Claude Code only")
    parser.add_argument("--timeout", type=float, default=3600, help="seconds for the CLI")
    parser.add_argument(
        "--server-timeout", type=float, default=900, help="seconds to start the sim"
    )
    parser.add_argument("--run-id", default=time.strftime("e2e-%Y%m%d-%H%M%S"))
    parser.add_argument("--no-video", action="store_true", help="skip the replay video")
    parser.add_argument("--output", type=Path, help="default: $XSTEER_OUTPUT/runs/<run_id>")
    parser.add_argument("--recovery-case", type=Path, help="Private verified recovery manifest")
    parser.add_argument("--history-condition", choices=("with", "without"))
    from xsteer.agents.iterate_memory import MODES, MemoryConfig

    parser.add_argument("--memory-mode", choices=MODES)
    parser.add_argument("--memory-k", type=int)
    parser.add_argument("--refresh-interval", type=int)
    parser.add_argument(
        "--iterate-harness", choices=("generic", "experience_aware"), default="generic"
    )
    parser.add_argument(
        "--natural-full-memory",
        action="store_true",
        help="Full current memory for a fresh Attempt A",
    )
    args = parser.parse_args(argv)
    if args.max_information_calls is not None and args.max_information_calls <= 0:
        parser.error("--max-information-calls must be positive")
    memory = None
    if args.natural_full_memory:
        if (
            args.memory_mode
            or args.recovery_case
            or args.history_condition
            or args.memory_k is not None
            or args.refresh_interval is not None
            or args.harness != "codex"
        ):
            parser.error("natural Full requires a fresh Codex episode")
        memory = MemoryConfig("full")
    elif args.memory_mode:
        try:
            memory = MemoryConfig(args.memory_mode, args.memory_k, args.refresh_interval)
        except ValueError as exc:
            parser.error(str(exc))
        if args.harness != "codex" or not args.recovery_case:
            parser.error("V4 requires Codex and a paired Reset case")
        if args.history_condition and args.history_condition != memory.condition:
            parser.error("history condition conflicts with memory mode")
        args.history_condition = memory.condition
    elif args.refresh_interval is not None:
        parser.error("--refresh-interval requires --memory-mode short")
    elif args.memory_k is not None:
        parser.error("--memory-k requires --memory-mode short")
    if bool(args.recovery_case) != bool(args.history_condition):
        parser.error("use --recovery-case together with --history-condition")
    if args.native_task:  # the robot server names native entries the same way
        args.entry = f"{args.platform}-native-{args.native_task}"
    args.auth = args.auth or DEFAULT_AUTH[args.harness]

    output = args.output or run_dir(args.run_id)
    seed_tag = "first" if args.seed is None else str(args.seed)
    episode = output / "agent" / f"{args.entry}__{seed_tag}"
    with episode_lease(episode):
        if memory:
            from xsteer.agents.cli_harness import cli_version, codex_bin

            if cli_version(codex_bin()) not in {"codex-cli 0.172.0", "codex-cli 0.174.0"}:
                parser.error("this memory adapter requires verified Codex CLI 0.172.0 or 0.174.0")
            episode.mkdir(parents=True, exist_ok=False)
        return run_episode(args, memory, memory_message, episode, output)


@contextmanager
def episode_lease(episode):
    """Keep simultaneous legacy or scoped launches from sharing a live workspace."""
    import fcntl
    import hashlib

    digest = hashlib.sha256(os.fsencode(episode.resolve())).hexdigest()
    directory = MEMORY_LOCK.parent / "episode-locks"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / digest).open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise HarnessError(f"episode is already running: {episode}") from exc
        yield


def run_episode(args, memory, memory_message, episode, output):
    workspace = episode / "workspace"
    if not memory:
        set_aside(episode)  # a rerun starts from an empty workspace (the earlier attempt is kept)
    workspace.mkdir(parents=True)
    token = secrets.token_hex(16)
    token_file = episode / ".robot_token"
    token_file.write_text(token)
    os.chmod(token_file, 0o600)

    pending = episode / "result_pending.json"
    pending.unlink(missing_ok=True)
    with memory_gate():
        proc, ready = start_robot_server(
            args, workspace, token, episode / "robot_server.log", pending
        )
    record: dict = {"entry": args.entry, "seed": ready.get("seed"), "robot": ready}
    try:
        if memory:
            from xsteer.agents.iterate_memory import bind_memory
            from xsteer.agents.memory_tools import prepare_scratch, scoped_shell

            record["memory"] = (
                memory.metadata()
                if args.natural_full_memory
                else bind_memory(memory, workspace, args.recovery_case, args.entry, ready["seed"])
            )
            (episode / "memory.json").write_text(json.dumps(record["memory"], indent=2))
            (workspace / "current").mkdir()
            (workspace / "current/public_calls.jsonl").touch()
            scratch = episode / "memory-scratch"
            prepare_scratch(workspace, scratch)
            code, diagnostic = scoped_shell(workspace, scratch, "test -r README.md")
        else:
            code, diagnostic = run_shell(workspace, "test -r README.md")
        if code:
            raise HarnessError(
                f"episode shell preflight failed (exit {code}): {diagnostic.strip()}"
            )
        robot = RobotClient(ready["ready"], token)
        command_budget = int(ready["max_commands"])
        information_budget = args.max_information_calls
        tool_budget = args.max_tool_calls or (
            command_budget + 2 * information_budget + 1
            if information_budget is not None
            else default_tool_budget(command_budget)
        )
        if information_budget is not None and tool_budget < information_budget + command_budget + 1:
            raise HarnessError("emergency tool limit must reserve all motion calls and finish")
        mcp = [
            sys.executable,
            str(REPO / "scripts/e2e_mcp_server.py"),
            "--robot-url",
            ready["ready"],
            "--token-file",
            str(token_file),
            "--workspace",
            str(workspace),
            "--log",
            str(episode / "mcp_transcript.jsonl"),
            "--max-tool-calls",
            str(tool_budget),
        ]
        if information_budget is not None:
            mcp.extend(["--max-information-calls", str(information_budget)])
        if memory:
            mcp.extend(["--memory-scratch", str(scratch)])
        from xsteer.agents.iterate_prompt import assemble_prompt

        memory_path = episode / "memory.json"
        metadata = json.loads(memory_path.read_text()) if memory_path.exists() else None
        try:
            prompt = assemble_prompt(
                first_message(robot.readme()), harness=args.iterate_harness, metadata=metadata
            )
        except ValueError as exc:
            raise HarnessError(str(exc)) from exc
        record["iterate_prompt"] = asdict(prompt)
        if prompt.memory_mode == "short" and memory is None:
            raise HarnessError("short memory requires a scoped session driver")
        run = CLIRun(
            harness=args.harness,
            model=args.model,
            effort=args.effort,
            auth=args.auth,
            mcp_command=mcp,
            first_message=(
                memory_message(robot.readme(), dict(record["memory"]))
                if memory and memory_message
                else prompt.first_message
            ),
            log_dir=episode,
            timeout_s=args.timeout,
            max_budget_usd=args.max_budget_usd,
        )
        record["max_tool_calls"] = tool_budget
        if information_budget is not None:
            record["max_information_calls"] = information_budget
        if memory and memory.mode == "short":
            from xsteer.agents.short_session import run_short

            options = (
                {"max_information_calls": information_budget}
                if information_budget is not None
                else {}
            )
            record["harness"] = run_short(run, memory, robot, workspace, tool_budget, **options)
        else:
            record["harness"] = run_cli(run)
        if not robot.health().get("finished"):
            # The model's API failing (subscription limit, overload, network) is not a model
            # failure: such an episode is recorded as invalid and rerun, not counted.
            invalid = infra_failure(args.harness, record["harness"])
            reason = f"infrastructure: {invalid}" if invalid else "the agent stopped without finish"
            record["ended_by_runner"] = robot.command(f"finish reason={json.dumps(reason)}")
            if invalid:
                record["invalid"] = invalid
        time.sleep(1)  # let the server write the result
        if not args.no_video:
            # The replay video (agent view | wrist, current command on top), rendered by the
            # robot server from the recorded states before it stops; failures only lose the video.
            video = robot._request("/render_video", {})
            record["video"] = video.get("video") or video.get("error") or video.get("skipped")
    except HarnessError as err:
        record["error"] = str(err)
        print(f"error: {err}", file=sys.stderr)
    finally:
        stop(proc)
        token_file.unlink(missing_ok=True)
    results = [e for e in ready["_events"] if "success" in e]
    record["result"] = results[-1] if results else None
    ended = str((record["result"] or {}).get("finished") or "")
    if ended.startswith("infrastructure:") and not record.get("invalid"):
        record["invalid"] = ended  # the simulator or harness failed, not the model
    record["robot"].pop("_events", None)
    harness = record.get("harness") or {}
    if harness.get("infra_error"):
        # The provider refused the model (usage / rate limit): no result row, so a batch retries
        # the episode instead of counting it as a failure. The pending row is kept for reference.
        record["infra_error"] = harness["infra_error"]
        if pending.exists():
            pending.rename(episode / "result_infra_error.json")
        print(f"error: infrastructure: {harness['infra_error']}", file=sys.stderr)
    if pending.exists():
        row = json.loads(pending.read_text())
        row["cost"] = model_cost(args.harness, harness, row.get("cost") or {})
        if record.get("invalid") or record.get("error"):
            # Kept for the record, outside results.jsonl: reports skip it, a batch resume reruns it.
            row["invalid"] = record.get("invalid") or record.get("error")
            append_result(output / "invalid.jsonl", json.dumps(row))
        else:
            append_result(output / "results.jsonl", json.dumps(row))
        record["result_row"] = row
        pending.unlink()
    (episode / "episode.json").write_text(json.dumps(record, indent=1, default=str))
    print(
        json.dumps(
            {
                "entry": args.entry,
                "success": (record["result"] or {}).get("success"),
                "invalid": record.get("invalid") or record.get("error"),
                "finish": (record["result"] or {}).get("finished"),
                "usd": harness.get("usd"),
                "usage": harness.get("usage"),
                "wall_s": harness.get("wall_s"),
                "dir": str(episode),
            }
        )
    )
    if "infra_error" in record:
        return 3
    return 0 if "error" not in record else 2


MEMORY_LOCK = Path(os.environ.get("XSTEER_E2E_STATE", "/tmp/xsteer_e2e_state")) / ".memory.lock"


@contextmanager
def memory_gate():
    """Start the simulator only with XSTEER_MIN_FREE_GB (default 6) of memory available.

    Machine-wide, across batches: one episode at a time waits for memory and keeps the lock
    until its robot server is ready (its scene loaded), so several episodes cannot start on
    the same reading. A RoboCasa365 robot server takes about 2.8 GB.
    """
    import fcntl

    need = float(os.environ.get("XSTEER_MIN_FREE_GB", "6"))
    if need <= 0:
        yield
        return
    MEMORY_LOCK.parent.mkdir(parents=True, exist_ok=True)
    with MEMORY_LOCK.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        waited = 0
        while available_gb() < need:
            time.sleep(30)
            waited += 30
        if waited:
            print(f"waited {waited} s for {need:g} GB of free memory", file=sys.stderr)
        yield


def available_gb() -> float:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 1048576
    return float("inf")


def infra_failure(harness: str, record: dict) -> str | None:
    """Why the CLI stopped because its model API failed, or None when the model just stopped."""
    if harness == "claude_code":
        if record.get("is_error"):
            return (record.get("final_text") or "API error").strip()[:300]
        return None
    errors = record.get("errors") or []
    if errors:
        last = errors[-1]
        message = (
            (last.get("error") or {}).get("message")
            if isinstance(last.get("error"), dict)
            else None
        )
        return str(message or last.get("message") or last)[:300]
    return None


if __name__ == "__main__":
    sys.exit(main())
