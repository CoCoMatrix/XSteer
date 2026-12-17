import json

from xsteer.agents.cli_harness import parse_claude_stream, parse_codex_stream


def write(path, events):
    path.write_text("".join(json.dumps(e) + "\n" for e in events))
    return path


def test_claude_usage_limit_is_an_infra_error(tmp_path):
    refused = {
        "type": "result", "is_error": True, "num_turns": 1, "api_error_status": 429,
        "api_error": "usage_limit_reached", "result": "You've hit your 5-hour limit",
    }  # fmt: skip
    summary = parse_claude_stream(write(tmp_path / "a.jsonl", [refused]))
    assert summary["infra_error"].startswith("usage_limit_reached (429)")
    normal = {"type": "result", "is_error": False, "num_turns": 30, "result": "done"}
    assert "infra_error" not in parse_claude_stream(write(tmp_path / "b.jsonl", [normal]))


def test_codex_failed_turn_is_an_infra_error(tmp_path):
    failed = {"type": "turn.failed", "error": {"message": "You've hit your usage limit"}}
    assert "infra_error" in parse_codex_stream(write(tmp_path / "a.jsonl", [failed]))
    tool = {"type": "error", "message": "tool robot returned an error"}
    assert "infra_error" not in parse_codex_stream(write(tmp_path / "b.jsonl", [tool]))


def test_cli_that_never_starts_is_an_infra_error(tmp_path, monkeypatch):
    from xsteer.agents import cli_harness

    monkeypatch.setattr(cli_harness, "STATE_ROOT", tmp_path / "state")
    monkeypatch.setattr(cli_harness, "cli_version", lambda binary: None)
    monkeypatch.setattr(
        cli_harness,
        "claude_command",
        lambda run, dirs: (["sh", "-c", "echo 'claude: not found' >&2; exit 127"], {}),
    )
    run = cli_harness.CLIRun(
        harness="claude_code", model="m", effort="high", auth="oauth", mcp_command=[],
        first_message="hi", log_dir=tmp_path / "log",
    )  # fmt: skip
    record = cli_harness.run_cli(run)
    assert record["infra_error"].startswith("the CLI produced no events (exit 127)")
    assert "not found" in record["infra_error"]
