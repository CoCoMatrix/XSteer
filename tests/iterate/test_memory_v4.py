import json
import tempfile
import unittest
from pathlib import Path

from xsteer.agents.e2e_tools import mcp_tool_list
from xsteer.agents.iterate_memory import MemoryConfig, OperationWindow
from xsteer.agents.memory_tools import MemoryTools, prepare_scratch


class Robot:
    def __init__(self, source):
        self.source = source
        self.n = 0
        self.commands = []

    def command(self, command):
        self.commands.append(command)
        if command.startswith("move_eef"):
            self.n += 1
        rel = f"obs/s{self.n:05d}_move_eef_head.jpg"
        from PIL import Image

        color = (self.n * 30 % 256, 100, 25)
        Image.new("RGB", (32, 32), color).save(self.source / rel, quality=95)
        return dict(
            ok=self.n != 2,
            state={"position": self.n},
            images={"head": rel},
            finished=command.startswith("finish"),
        )

    def _request(self, path):
        assert path == "/memory-clock"
        return dict(step=self.n * 3, seconds=self.n * 0.125)


class MemoryTests(unittest.TestCase):
    def test_windows(self):
        for k in (3, 5, 10, 20):
            config = MemoryConfig("short") if k == 5 else MemoryConfig("short", k)
            window = OperationWindow(config, "task", {}, {})
            window.complete(
                "robot", {"command": "status"}, "START-ONLY", state={}, images={}, step=0, seconds=0
            )
            for i in range(k + 3):
                snapshot = dict(
                    state={"i": i},
                    images={"head": f"image-{i:03}"},
                    step=(i + 1) * 2,
                    seconds=(i + 1) * 0.25,
                )
                window.complete(
                    "robot", {"command": f"move_eef x={i}"}, {"ok": i % 2 == 0}, **snapshot
                )
                window.complete("robot", {"command": "observe"}, f"query-{i:03}", **snapshot)
                view = window.projection(input_tokens=42)
                self.assertEqual(len(view["operations"]), min(i + 1, k))
                self.assertEqual(view["latest_images"], snapshot["images"])
            text = json.dumps(view)
            for marker in ["START-ONLY", "query-002", "image-001"]:
                self.assertNotIn(marker, text)
            self.assertIn("query-003", text)
            self.assertEqual(
                view["metrics"],
                dict(robot_commands=k, sim_seconds=k * 0.25, input_tokens=42, control_steps=2 * k),
            )

    def test_modes(self):
        for mode in ("full", "cross_attempt", "short"):
            with self.subTest(mode=mode):
                m = MemoryConfig(mode)
                meta = m.metadata(False) if mode == "cross_attempt" else m.metadata()
                self.assertEqual(
                    meta["previous_outcome"], "FAILURE" if mode == "cross_attempt" else None
                )
                self.assertEqual(
                    [x["name"] for x in mcp_tool_list()], ["robot", "shell", "view_images"]
                )
        for mode, k in [("short", 0), ("full", 5), ("other", None), ("short", True)]:
            with self.assertRaises(ValueError):
                MemoryConfig(mode, k)

    def test_real_shell_scopes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("left", "right"):
                p = root / name
                (p / "current").mkdir(parents=True)
                (p / "obs").mkdir()
                (p / "README.md").write_text(name)
                (p / "obs/frame.jpg").write_bytes(name.encode())
                prepare_scratch(p, root / (name + "-scratch"))
            for name in ("left", "right"):
                p = root / name
                core = MemoryTools(Robot(p), p, 10, scratch=root / (name + "-scratch"))
                cmd = (
                    f"test ! -e {root}/left && test ! -e /mnt && cat README.md && echo note > plan"
                )
                out, err = core.call("shell", {"command": cmd})
                self.assertFalse(err, out)
                self.assertIn(name, out[0]["text"])
                self.assertTrue(
                    core.call(
                        "view_images",
                        {"paths": [f"../{'right' if name == 'left' else 'left'}/obs/frame.jpg"]},
                    )[1]
                )
                self.assertFalse(core.call("view_images", {"paths": ["obs/frame.jpg"]})[1])
                self.assertTrue(core.call("shell", {"command": "echo modified > README.md"})[1])


def mock_episode(root, with_history):
    """Stand-in for the output of the existing verified Reset prepare step."""
    ws = root / "episode/workspace"
    (ws / "obs").mkdir(parents=True)
    (ws / "current").mkdir()
    (ws / "README.md").write_text("B instruction")
    (ws.parent / "reproduction.json").write_text(json.dumps({"witness_sha256": "frozen-B"}))
    case = root / "case.json"
    case.write_text(
        json.dumps(
            dict(
                task="Test",
                seed=1,
                protocol="reset_full_experience",
                source="A",
                verified_witness_sha256="frozen-B",
                episode1_final_success=False,
            )
        )
    )
    if with_history:
        source = root / "A"
        replay = source / "replay/Test__1"
        replay.mkdir(parents=True)
        meta = dict(
            entry_id="Test",
            seed=1,
            steps=1,
            instruction="B instruction",
            final_success=False,
            cameras=["head"],
        )
        (replay / "meta.json").write_text(json.dumps(meta))
        agent = source / "agent/Test__1"
        obs = agent / "workspace/obs"
        obs.mkdir(parents=True)
        (obs / "s00001_move_eef_head.jpg").write_bytes(b"old-camera")
        (agent / "episode.json").write_text("{}")
        (agent / "codex_stream.jsonl").write_text(
            json.dumps(
                dict(
                    type="item.completed",
                    item=dict(type="agent_message", text="I THINK I SUCCEEDED"),
                )
            )
            + "\n"
        )
        long = "A_FEEDBACK" * 1700 + "TAIL"
        command = dict(command="move_eef", args={"x": 1}, step=1, reply={"text": long})
        (source / "commands").mkdir()
        (source / "commands/Test__1.jsonl").write_text(json.dumps(command) + "\n")
        (agent / "mcp_transcript.jsonl").write_text(
            json.dumps(
                dict(
                    ev="tool",
                    name="robot",
                    arguments={"command": "move_eef x=1"},
                    output=[long],
                    images=0,
                    is_error=False,
                )
            )
            + "\n"
        )
        hist = ws / "history"
        hist.mkdir()
        (hist / "actions.jsonl").write_text(
            json.dumps(dict(command="move_eef", args={"x": 1}, end=1, feedback={"text": long}))
            + "\n"
        )
        (hist / "episode1.json").write_text(
            json.dumps(
                dict(
                    original_task_instruction="B instruction",
                    executed_motion_steps=1,
                    environment_final_success=False,
                    agent_completion_statement=None,
                )
            )
        )
        for i in range(2):
            (hist / f"frame_{i:05}.jpg").write_bytes(b"old-camera")
    return ws, case


class BoundToolsTests(unittest.TestCase):
    def test_paired_concurrent(self):
        from concurrent.futures import ThreadPoolExecutor

        from xsteer.agents.iterate_memory import bind_memory

        def run(root, mode):
            cross = mode == "cross_attempt"
            ws, case = mock_episode(root, cross)
            meta = bind_memory(MemoryConfig(mode), ws, case, "Test", 1)
            self.assertEqual(meta["previous_outcome"], "FAILURE" if cross else None)
            scratch = root / "scratch"
            prepare_scratch(ws, scratch)
            core = MemoryTools(Robot(ws), ws, 20, scratch=scratch)
            if cross:
                out, err = core.call(
                    "shell",
                    {
                        "command": (
                            "tail -c 10 history/public_calls.jsonl; "
                            "tail -c 12 history/actions.jsonl"
                        )
                    },
                )
                self.assertFalse(err)
                self.assertIn("TAIL", out[0]["text"])
                self.assertFalse(
                    core.call("view_images", {"paths": ["history/frame_00001.jpg"]})[1]
                )
                self.assertIn("I THINK I SUCCEEDED", (ws / "history/episode1.json").read_text())
            else:
                self.assertTrue(core.call("shell", {"command": "cat history/episode1.json"})[1])
                self.assertTrue(core.call("view_images", {"paths": ["history/frame_00001.jpg"]})[1])
            for i in range(8):
                core.call("robot", {"command": f"move_eef x={i}"})
            out, err = core.call(
                "shell", {"command": "tail -n 8 current/public_calls.jsonl | head -n 1"}
            )
            self.assertFalse(err)
            self.assertIn("move_eef x=0", out[0]["text"])

        with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(2) as pool:
            jobs = [pool.submit(run, Path(tmp) / mode, mode) for mode in ("full", "cross_attempt")]
            for job in jobs:
                job.result()

    def test_wrong_binding(self):
        from xsteer.agents.iterate_memory import bind_memory

        with tempfile.TemporaryDirectory() as tmp:
            ws, case = mock_episode(Path(tmp), True)
            with self.assertRaises(ValueError):
                bind_memory(MemoryConfig("full"), ws, case, "Test", 1)
            with self.assertRaises(ValueError):
                bind_memory(MemoryConfig("cross_attempt"), ws, case, "Other", 1)
            bits = json.loads(case.read_text())
            bits["episode1_final_success"] = True
            case.write_text(json.dumps(bits))
            with self.assertRaises(ValueError):
                bind_memory(MemoryConfig("cross_attempt"), ws, case, "Test", 1)


class EntryPointTests(unittest.TestCase):
    def test_normal_runner_routing(self):
        from contextlib import ExitStack, redirect_stdout
        from io import StringIO
        from unittest.mock import Mock, patch

        from scripts import e2e_run
        from xsteer.agents.cli_harness import HarnessError

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for mode in ("generic", "cross_attempt", "full", "short"):
                fixture = root / ("fixture-" + mode)
                template, case = mock_episode(fixture, mode == "cross_attempt")
                output = root / mode
                received = []
                messages = []

                def start(args, workspace, token, log, pending, template=template):
                    import shutil

                    for name in ("obs", "README.md", "history"):
                        source = template / name
                        if source.is_dir():
                            shutil.copytree(source, workspace / name)
                        elif source.exists():
                            shutil.copyfile(source, workspace / name)
                    shutil.copyfile(
                        template.parent / "reproduction.json",
                        workspace.parent / "reproduction.json",
                    )
                    return Mock(), dict(ready="mock", seed=1, max_commands=20, _events=[])

                def capture(run, *args, messages=messages):
                    messages.append(run.first_message)
                    return {"exit_code": 0}

                def callback(readme, metadata, received=received):
                    received.append(metadata)
                    return json.dumps(metadata)

                client = Mock()
                client.readme.return_value = "task"
                client.health.return_value = {"finished": True}
                argv = [
                    "--platform",
                    "robotwin",
                    "--entry",
                    "Test",
                    "--seed",
                    "1",
                    "--harness",
                    "codex",
                    "--model",
                    "mock",
                    "--output",
                    str(output),
                    "--no-video",
                ]
                if mode != "generic":
                    argv += ["--memory-mode", mode, "--recovery-case", str(case)]
                with ExitStack() as stack:
                    for obj, name, value in [
                        (e2e_run, "start_robot_server", start),
                        (e2e_run, "run_cli", capture),
                        (e2e_run, "stop", Mock()),
                        (e2e_run, "RobotClient", Mock(return_value=client)),
                    ]:
                        stack.enter_context(patch.object(obj, name, value))
                    stack.enter_context(
                        patch(
                            "xsteer.agents.cli_harness.cli_version",
                            return_value="codex-cli 0.172.0",
                        )
                    )
                    stack.enter_context(
                        patch("xsteer.agents.short_session.run_short", side_effect=capture)
                    )
                    stack.enter_context(patch.dict("os.environ", {"XSTEER_MIN_FREE_GB": "0"}))
                    stack.enter_context(patch.object(e2e_run.time, "sleep"))
                    stack.enter_context(redirect_stdout(StringIO()))
                    self.assertEqual(e2e_run.main(argv, memory_message=callback), 0)
                    if mode == "generic":
                        self.assertEqual(received, [])
                        self.assertEqual(messages, [e2e_run.first_message("task")])
                    else:
                        self.assertEqual(
                            received[0]["previous_outcome"],
                            "FAILURE" if mode == "cross_attempt" else None,
                        )
                        self.assertEqual(
                            received[0]["previous_history_available"], mode == "cross_attempt"
                        )
                        self.assertEqual(json.loads(messages[0]), received[0])
            with e2e_run.episode_lease(root / "same-path"):
                with self.assertRaises(HarnessError), e2e_run.episode_lease(root / "same-path"):
                    self.fail("duplicate episode lease")


def test_robotwin_clock_starts_at_zero_and_excludes_validation():
    from threading import Thread
    from types import SimpleNamespace

    from xsteer.agents.e2e_tools import RobotClient
    from xsteer.agents.robot_http import make_server

    env = SimpleNamespace(scene=SimpleNamespace(get_timestep=lambda: 0.004))
    replay = SimpleNamespace(initial_physics_tick=0)
    session = SimpleNamespace(
        adapter=SimpleNamespace(name="robotwin", env=env), replay=replay, step=0, outcome=None
    )
    with make_server(session, token="mock") as server:
        worker = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        worker.start()
        try:
            client = RobotClient(f"http://127.0.0.1:{server.server_port}", "mock")
            assert client._request("/memory-clock") == {"step": 0, "seconds": 0}
            replay.initial_physics_tick = 17
            env.history_physics_ticks = 48
            session.step = 3
            session.outcome = SimpleNamespace(evaluation={"terminal_validation_ticks": 6})
            assert client._request("/memory-clock") == {"step": 3, "seconds": 0.1}
        finally:
            server.shutdown()
            worker.join()


def test_stale_parallel_login_cannot_replace_refreshed_source(tmp_path, monkeypatch):
    import hashlib

    from xsteer.agents import cli_harness

    source = tmp_path / "source"
    source.mkdir()
    monkeypatch.setattr(cli_harness, "CODEX_SOURCE_HOME", source)
    monkeypatch.setattr(cli_harness, "CODEX_AUTH_LOCK", tmp_path / "lock")
    config = tmp_path / "config"
    config.mkdir()
    dirs = dict(root=tmp_path, config=config)
    (source / "auth.json").write_text('{"last_refresh": 1}')
    originally = (source / "auth.json").read_bytes()
    (tmp_path / "login-source.sha256").write_text(hashlib.sha256(originally).hexdigest())
    (config / "auth.json").write_text('{"last_refresh": 2}')
    assert "written back to the source" in cli_harness.codex_write_back(dirs)
    (config / "auth.json").write_bytes(originally)
    assert cli_harness.codex_write_back(dirs) is None
    assert json.loads((source / "auth.json").read_text())["last_refresh"] == 2
