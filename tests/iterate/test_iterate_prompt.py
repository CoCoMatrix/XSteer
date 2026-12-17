"""Offline initial-message checks with real control documentation and mock public metadata."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from platforms.robocasa365.policy_io import RoboCasa365PolicyIO
from platforms.robotwin.policy_io import RoboTwinPolicyIO
from scripts import e2e_run
from xsteer.agents.e2e_harness import E2EConfig, RobotSession
from xsteer.agents.e2e_tools import first_message
from xsteer.agents.iterate_prompt import COMMON, MEMORY_MODES, assemble_prompt
from xsteer.schema.suite import SuiteEntry

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = Path(__file__).parent / "fixtures"
ACCESS = (
    "Use shell to read history/episode1.json and inspect indexed rows of history/actions.jsonl "
    "and history/tools.jsonl. Use view_images on selected history/frame_NNNNN.jpg files."
)


def metadata(mode):
    cross = mode == "cross_attempt"
    return dict(
        memory_mode=mode,
        memory_k=5 if mode == "short" else None,
        previous_history_available=cross,
        previous_outcome="FAILURE" if cross else None,
        history_access_description=ACCESS if cross else "",
    )


def public_readme(platform, workspace):
    policy_io = RoboTwinPolicyIO if platform == "robotwin" else RoboCasa365PolicyIO
    entry = SuiteEntry.model_validate_json((EXAMPLES / f"{platform}.json").read_text())
    adapter = SimpleNamespace(name=platform)
    io = policy_io(adapter)
    if platform == "robocasa365":
        io.mobility_limits = lambda: {"torso_range_m": (0, 0.34)}
    session = RobotSession(adapter, entry, entry.seeds[0], workspace, E2EConfig(200), io=io)
    return session.readme(), entry.instruction


@pytest.mark.parametrize("platform", ["robotwin", "robocasa365"])
@pytest.mark.parametrize("mode", MEMORY_MODES)
def test_complete_message(platform, mode, tmp_path):
    readme, instruction = public_readme(platform, tmp_path)
    base = first_message(readme)
    prompt = assemble_prompt(base, harness="experience_aware", metadata=metadata(mode))
    assert instruction in readme
    assert prompt.first_message.startswith(base + "\n\n" + COMMON + "\n\n")
    assert prompt.memory_mode == mode
    if mode == "cross_attempt":
        assert "Previous attempt outcome: FAILURE" in prompt.first_message
        assert ACCESS in prompt.first_message
    if platform == "robotwin":
        assert prompt.first_message == (EXAMPLES / f"{mode}.txt").read_text()
    else:
        assert "move_base" in readme and "torso height" in readme


@pytest.mark.parametrize("mode", ["full", "short"])
def test_scoped_prompts_independent_of_prior_and_evicted_data(mode):
    public = metadata(mode)
    clean = assemble_prompt("control", harness="experience_aware", metadata=public)
    private = dict(
        public,
        previous_outcome="SUCCESS",
        history_access_description=ACCESS,
        previous_history="transcript",
        previous_length=871,
        previous_observations=["frame"],
        earlier_reflection="evicted plan",
        reference_plan="expert solution",
        task_kwargs={"private_offset": 0.345},
        diagnosis="evaluator-only explanation",
    )
    assert assemble_prompt("control", harness="experience_aware", metadata=private) == clean
    assert "history/" not in clean.first_message
    assert "Previous attempt outcome:" not in clean.first_message


@pytest.mark.parametrize(
    "outcome,label",
    [(True, "SUCCESS"), (False, "FAILURE"), ("SUCCESS", "SUCCESS"), ("FAILURE", "FAILURE")],
)
def test_direct_evaluator_outcome(outcome, label):
    meta = dict(metadata("cross_attempt"), previous_outcome=outcome, agent_claim="I succeeded")
    text = assemble_prompt("robot", harness="experience_aware", metadata=meta).first_message
    assert f"Previous attempt outcome: {label}\n" in text
    assert "I succeeded" not in text


@pytest.mark.parametrize("k", [1, 5, 12, "default"])
def test_display_window(k):
    meta = metadata("short")
    if k == "default":
        meta.pop("memory_k")
        k = 5
    else:
        meta["memory_k"] = k
    text = assemble_prompt("robot", harness="experience_aware", metadata=meta).first_message
    assert f"most recent {k} robot interactions" in text


@pytest.mark.parametrize(
    "meta",
    [
        None,
        {},
        dict(metadata("cross_attempt"), previous_outcome=None),
        dict(metadata("cross_attempt"), history_access_description="  "),
        dict(metadata("full"), previous_history_available=True),
        dict(metadata("short"), memory_k=False),
        dict(metadata("short"), memory_k=0),
    ],
)
def test_invalid_scope(meta):
    with pytest.raises(ValueError):
        assemble_prompt("robot", harness="experience_aware", metadata=meta)


@pytest.mark.parametrize("scope", [None, *MEMORY_MODES])
def test_generic_unchanged(scope):
    meta = None if scope is None else metadata(scope)
    base = first_message("original control instructions\n")
    assert assemble_prompt(base, metadata=meta).first_message == base


@pytest.mark.parametrize("mode", [*MEMORY_MODES, None])
def test_runner_logs_message_and_preserves_cli_configuration(mode, tmp_path, monkeypatch):
    # Exercise the normal CLI construction, accounting and episode writer without a server or model.
    readme, _ = public_readme("robotwin", tmp_path)

    def start(args, workspace, token, log, pending):
        if mode is not None:
            (workspace.parent / "memory.json").write_text(json.dumps(metadata(mode)))
        return Mock(), dict(ready="mock", max_commands=80, _events=[])

    monkeypatch.setattr(e2e_run, "start_robot_server", start)
    monkeypatch.setattr(e2e_run, "run_shell", lambda *args: (0, ""))
    monkeypatch.setattr(e2e_run, "RobotClient", lambda *args: Mock(readme=lambda: readme))
    monkeypatch.setattr(e2e_run, "stop", lambda proc: None)
    monkeypatch.setattr(e2e_run.time, "sleep", lambda seconds: None)
    monkeypatch.setenv("XSTEER_MIN_FREE_GB", "0")
    usage = {"input_tokens": 123, "output_tokens": 8}
    args = [
        "--platform",
        "robotwin",
        "--entry",
        "RT-E-B",
        "--output",
        str(tmp_path),
        "--harness",
        "codex",
        "--model",
        "mock",
        "--no-video",
        "--iterate-harness",
        "experience_aware",
    ]
    with patch.object(e2e_run, "run_cli", return_value={"usage": usage}) as cli:
        status = e2e_run.main(args)
        if mode in (None, "short"):
            cli.assert_not_called()
            assert status == 2
            record = json.loads(next(tmp_path.rglob("episode.json")).read_text())
            if mode == "short":
                assert "scoped session driver" in record["error"]
                assert record["iterate_prompt"]["memory_mode"] == "short"
            else:
                assert "metadata" in record["error"]
            return
        assert status == 0
    (run,) = cli.call_args.args
    cli.assert_called_once()
    assert (run.model, run.effort, run.timeout_s) == ("mock", "high", 3600)
    record = json.loads((run.log_dir / "episode.json").read_text())
    assert record["iterate_prompt"] == dict(
        harness="experience_aware",
        memory_mode=mode,
        memory_k=metadata(mode)["memory_k"],
        first_message=run.first_message,
    )
    assert record["max_tool_calls"] == 200 and record["harness"]["usage"] == usage


@pytest.mark.parametrize("mode", MEMORY_MODES)
def test_private_fields_never_extend_guidance(mode):
    public = metadata(mode)
    clean = assemble_prompt("control", harness="experience_aware", metadata=public)
    augmented = dict(
        public,
        task_kwargs={"support_height": 0.035},
        evaluator_diagnosis="private diagnosis",
        expert_strategy="private solution",
        reflection="expired assistant text",
    )
    assert assemble_prompt("control", harness="experience_aware", metadata=augmented) == clean


def test_blockwise_configuration():
    from xsteer.agents.iterate_memory import MemoryConfig

    assert MemoryConfig("short", 5).refresh_interval == 1
    for mode, interval in [("full", 1), ("cross_attempt", 5), ("short", 0), ("short", True)]:
        with pytest.raises(ValueError):
            MemoryConfig(mode, refresh_interval=interval)
    for k, interval in [(3, 5), (10, 2), (20, 7)]:
        meta = MemoryConfig("short", k, interval).metadata()
        prompt = assemble_prompt("control", harness="experience_aware", metadata=meta).first_message
        assert f"operation {k + interval} and every {interval}" in prompt
        assert f"up to {k + interval - 1} interactions" in prompt
