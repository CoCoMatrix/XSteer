import io
import json
import threading

import numpy as np
import pytest
from test_e2e_harness import ENTRY, Arm, ArmIO

from xsteer.agents import cli_harness as C
from xsteer.agents import e2e_harness as E
from xsteer.agents import e2e_tools as T
from xsteer.agents.robot_http import make_server


class FlangeIO(ArmIO):
    """The platform reports a flange 0.1 m behind the grasp point and has a native step limit."""

    tcp_offset = (0.1, 0.0, 0.0)
    e2e_frame = "the test frame"

    def __init__(self, adapter):
        super().__init__(adapter)
        self.limit = 300

    def native_step_limit(self):
        return 300

    def set_step_limit(self, steps):
        self.limit = steps


def flange_session(tmp_path, **config):
    adapter = Arm()
    robot = E.RobotSession(
        adapter, ENTRY, 0, tmp_path / "ws", E.E2EConfig(**config), io=FlangeIO(adapter)
    )
    return robot, robot.start()


def test_command_scale_multiplies_the_task_scaled_budget(tmp_path):
    robot, first = flange_session(
        tmp_path, max_steps=None, max_commands=None, motion_scale=2.0, command_scale=2.0
    )
    assert robot.config.max_commands == 2 * E.MIN_AUTO_CALLS  # 300 / 10 -> 40, doubled
    assert first["budget_left"]["robot_commands"] == 80
    assert robot.config.max_steps == 600  # the motion budget is unchanged


def test_speed_limit_walks_the_target_and_is_documented(tmp_path):
    fast, _ = flange_session(tmp_path / "a", max_steps=400)
    slow, _ = flange_session(tmp_path / "b", max_steps=400, max_ee_speed=0.05)
    assert "0.05 m/s" in slow.readme() and "m/s and turns" not in fast.readme()
    x, y, z = (fast._to_tcp(fast._observation()["state"]["ee_pose"])[:3]).tolist()
    args = {"x": f"{x + 0.05:.4f}", "y": f"{y:.4f}", "z": f"{z:.4f}"}
    move = {"command": "move_eef", "args": args}
    quick, ramped = fast.handle(move), slow.handle(move)
    assert quick["arrived"] and ramped["arrived"]
    hz = slow.io.embodiment.control_hz
    assert ramped["control_steps"] >= 0.05 / 0.05 * hz - 1 > quick["control_steps"]


def test_explicit_step_budget_lifts_the_native_limit(tmp_path):
    robot, _ = flange_session(tmp_path, max_steps=900)  # e.g. a replay of a motion_scale run
    assert robot.io.limit == 900
    robot, _ = flange_session(tmp_path / "b", max_steps=200)
    assert robot.io.limit == 300  # a smaller budget leaves the native limit alone


def test_acceleration_profile_reaches_full_speed_and_stops():
    progress, total = E._motion_profile(1.0, 0.0)
    assert total == 1.0 and progress(0.25) == pytest.approx(0.25)
    progress, total = E._motion_profile(1.0, 0.25)
    assert total == pytest.approx(1.25)
    ts = np.linspace(0, total, 101)
    s = [progress(t) for t in ts]
    assert s[0] == 0 and s[-1] == pytest.approx(1.0) and all(np.diff(s) >= -1e-12)
    assert np.max(np.diff(s) / np.diff(ts)) == pytest.approx(1.0, rel=0.02)  # full speed
    progress, total = E._motion_profile(0.1, 0.25)  # too short: a triangle
    assert total == pytest.approx(2 * np.sqrt(0.025)) and progress(total) == pytest.approx(1.0)


def test_accelerated_ramp_takes_longer_and_still_arrives(tmp_path):
    plain, _ = flange_session(tmp_path / "a", max_steps=400, max_ee_speed=0.05)
    smooth, _ = flange_session(tmp_path / "b", max_steps=400, max_ee_speed=0.05, ee_accel_s=0.3)
    x, y, z = (plain._to_tcp(plain._observation()["state"]["ee_pose"])[:3]).tolist()
    args = {"x": f"{x + 0.05:.4f}", "y": f"{y:.4f}", "z": f"{z:.4f}"}
    move = {"command": "move_eef", "args": args}
    a, b = plain.handle(move), smooth.handle(move)
    assert a["arrived"] and b["arrived"]
    start = smooth._to_tcp(smooth._observation()["state"]["ee_pose"])
    target = start + np.r_[0.05, 0, 0, 0, 0, 0, 0]
    hz = smooth.io.embodiment.control_hz
    assert len(plain._ramp(start, target, hz)) == round(1.0 * hz) - 1
    assert len(smooth._ramp(start, target, hz)) == round(1.3 * hz) - 1


def test_step_slack_accepts_a_target_just_past_the_limit(tmp_path):
    strict, _ = flange_session(tmp_path / "a", max_steps=400)
    loose, _ = flange_session(tmp_path / "b", max_steps=400, step_slack_m=0.005)
    x = strict._to_tcp(strict._observation()["state"]["ee_pose"])[0]
    move = f"move_eef x={x + 0.1004:.4f}"
    assert "rejected" in strict.handle(move)["error"]
    assert "error" not in loose.handle(move)


class HomingIO(FlangeIO):
    def finish_rule(self):
        return "Before you finish, move the arm back to its start pose."


def test_finish_rule_is_added_to_the_task_only_when_enabled(tmp_path):
    def session(path, **config):
        adapter = Arm()
        robot = E.RobotSession(
            adapter, ENTRY, 0, path, E.E2EConfig(max_steps=400, **config), io=HomingIO(adapter)
        )
        robot.start()
        return robot

    on, off = session(tmp_path / "a", finish_rules=True), session(tmp_path / "b")
    assert "back to its start pose" in on.readme() and on.finish_rule
    assert ENTRY.instruction in on.readme()
    assert "back to its start pose" not in off.readme() and off.finish_rule is None


class GuardedIO(FlangeIO):
    """Holds the arm and reports a flip whenever the target is beyond x = 0.33."""

    blocked = None

    def set_ik_guard(self, rad):
        self.guard = rad

    def ik_blocked(self):
        return self.blocked or {}

    def action_from_standard(self, action):
        if action["ee_pose"][0] > 0.33:
            self.blocked = {"main": "flip"}
            action = dict(action, ee_pose=self.adapter.pose.copy())
        return super().action_from_standard(action)


def test_ik_guard_stops_the_move_and_says_why(tmp_path):
    adapter = Arm()
    robot = E.RobotSession(
        adapter, ENTRY, 0, tmp_path / "ws",
        E.E2EConfig(max_steps=400, max_ee_speed=0.05, ik_guard_rad=0.5), io=GuardedIO(adapter),
    )  # fmt: skip
    robot.start()
    assert robot.io.guard == 0.5 and "(`blocked`)" in robot.readme()
    x = robot._to_tcp(robot._observation()["state"]["ee_pose"])[0]
    reply = robot.handle(f"move_eef x={x + 0.08:.4f}")
    assert "different joint configuration" in reply["blocked"] and not reply["arrived"]
    with pytest.raises(ValueError, match="IK guard"):
        E.RobotSession(
            Arm(), ENTRY, 0, tmp_path / "b", E.E2EConfig(max_steps=400, ik_guard_rad=0.5),
            io=FlangeIO(Arm()),
        ).start()  # fmt: skip


def test_grasp_point_is_reported_and_commanded(tmp_path):
    robot, first = flange_session(tmp_path, max_steps=400)
    # START is turned 180 deg about x; the offset along the ee x axis stays along +x
    flange = E.np.r_[0.3, 0.0, 0.5]
    tcp = flange + E.quat_to_mat([0.0, 1.0, 0.0, 0.0]) @ np.array([0.1, 0, 0])
    assert first["state"]["ee_position_m"] == pytest.approx(tcp.round(4).tolist())
    reply = robot.handle(f"move_eef x={tcp[0] + 0.05:.4f}")
    assert reply["arrived"]
    assert reply["state"]["ee_position_m"][0] == pytest.approx(tcp[0] + 0.05, abs=0.006)
    assert robot.adapter.pose[0] == pytest.approx(0.35, abs=0.006)  # the flange moved as much
    assert "the test frame" in robot.readme()


def test_task_scaled_budgets(tmp_path):
    robot, first = flange_session(tmp_path, max_steps=None, max_commands=None, motion_scale=2.0)
    assert robot.native_step_limit == 300
    assert robot.config.max_steps == 600 and robot.io.limit == 600
    assert robot.config.max_commands == E.MIN_AUTO_CALLS  # 300 / 10 = 30 -> raised to 40
    assert first["budget_left"] == {
        "robot_commands": 40,
        "motion_steps": 600,
        "motion_seconds": 30.0,
    }
    assert "at most 40 robot commands" in robot.readme()


def test_quaternion_target_and_report(tmp_path):
    robot, first = flange_session(tmp_path, max_steps=400, orientation="quat")
    assert first["state"]["ee_quat_wxyz"] == pytest.approx([0.0, 1.0, 0.0, 0.0], abs=1e-4)
    # pitch = 90 deg about y as a quaternion: the gimbal-lock pose, commanded without Euler angles
    half = np.sqrt(0.5)
    reply = robot.handle(f"move_eef qw={half:.6f} qx=0 qy={half:.6f} qz=0")
    assert reply["ok"] and reply["arrived"]
    assert reply["state"]["ee_quat_wxyz"] == pytest.approx([half, 0, half, 0], abs=1e-3)
    assert reply["budget_left"]["motion_steps"] == 400 - robot.step
    for bad in (
        "move_eef qw=1 qx=0",
        "move_eef qw=1 qx=0 qy=0 qz=0 yaw=10",
        "move_eef qw=0 qx=0 qy=0 qz=0",
    ):
        assert not robot.handle(bad)["ok"]


def test_axes_targets_and_report(tmp_path):
    robot, first = flange_session(tmp_path, max_steps=400)  # orientation "axes" is the default
    assert first["state"]["ee_approach"] == [1.0, 0.0, 0.0]
    assert first["state"]["ee_closing"] == [0.0, -1.0, 0.0]
    # Only approach: point straight down; the closing direction (already horizontal) stays.
    reply = robot.handle("move_eef approach=down")
    assert reply["ok"] and reply["arrived"], reply
    assert reply["state"]["ee_approach"] == pytest.approx([0, 0, -1], abs=2e-3)
    assert reply["state"]["ee_closing"] == pytest.approx([0, -1, 0], abs=2e-3)
    # Both, unnormalised and slightly off perpendicular: straightened, approach kept. From
    # closing -y, [1, 1, 0] is 135 deg away and its reverse (the same grasp) 45 deg.
    reply = robot.handle("move_eef approach=0,0,-2 closing=[1,1,0.1]")
    assert reply["ok"] and reply["arrived"], reply
    half = np.sqrt(0.5)
    assert reply["state"]["ee_closing"] == pytest.approx([-half, -half, 0], abs=2e-3)
    # Only closing, approach unchanged.
    reply = robot.handle("move_eef closing=-x")
    assert reply["ok"] and reply["arrived"], reply
    assert reply["state"]["ee_approach"] == pytest.approx([0, 0, -1], abs=2e-3)
    assert reply["state"]["ee_closing"] == pytest.approx([-1, 0, 0], abs=2e-3)
    # A request that is a half turn from here is no turn at all.
    steps = robot.step
    reply = robot.handle("move_eef approach=down closing=+x")
    assert reply["ok"] and reply["arrived"] and reply["state"]["ee_closing"] == [-1.0, 0.0, 0.0]
    assert robot.step - steps <= 3
    for bad, words in (
        ("move_eef approach=down closing=0,0.3,-1", "perpendicular"),
        ("move_eef closing=down", "perpendicular"),
        ("move_eef approach=sideways", "three numbers"),
        ("move_eef approach=0,0,0", "three numbers"),
        ("move_eef yaw=30", "orientation: approach, closing"),
    ):
        reply = robot.handle(bad)
        assert not reply["ok"] and words in reply["error"], (bad, reply)


class TurnedGripperIO(FlangeIO):
    """A gripper that points along the ee z axis and closes along the ee x axis."""

    gripper_axes = ((0.0, 0.0, 1.0), (1.0, 0.0, 0.0))


def test_axes_use_the_platform_gripper_axes(tmp_path):
    adapter = Arm()
    robot = E.RobotSession(
        adapter,
        ENTRY,
        0,
        tmp_path / "ws",
        E.E2EConfig(max_steps=400, max_step_displacement=1.0),
        io=TurnedGripperIO(adapter),
    )
    first = robot.start()
    assert first["state"]["ee_approach"] == [0.0, 0.0, -1.0]  # START maps ee z to world -z
    assert first["state"]["ee_closing"] == [1.0, 0.0, 0.0]
    reply = robot.handle("move_eef closing=+y")
    assert reply["ok"] and reply["arrived"], reply
    assert reply["state"]["ee_closing"] == pytest.approx([0, 1, 0], abs=2e-3)
    assert E.quat_to_mat(adapter.pose[3:])[:, 0] == pytest.approx([0, 1, 0], abs=2e-3)


@pytest.mark.parametrize("mode", E.ORIENTATIONS)
def test_readme_shows_only_its_orientation_format(tmp_path, mode):
    robot, first = flange_session(tmp_path, max_steps=400, orientation=mode)
    readme = robot.readme()
    fields = {"axes": "ee_approach", "rpy": "ee_rpy_deg", "quat": "ee_quat_wxyz"}
    args = {"axes": "[approach=..]", "rpy": "[roll=..]", "quat": "[qw=..]"}
    for other in E.ORIENTATIONS:
        assert (fields[other] in readme) == (other == mode)
        assert (args[other] in readme) == (other == mode)
        assert (fields[other] in first["state"]) == (other == mode)


def serve(robot):
    server = make_server(robot, port=0, token="t")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_port}"


def test_tool_core_robot_view_and_budget(tmp_path):
    robot, _ = flange_session(tmp_path, max_steps=400, max_commands=20)
    server, url = serve(robot)
    try:
        client = T.RobotClient(url, "t")
        assert client.health()["max_commands"] == 20
        core = T.ToolCore(client, tmp_path / "ws", max_tool_calls=3, log_path=tmp_path / "t.jsonl")
        content, error = core.call("robot", {"command": "status"})
        status = json.loads(content[0]["text"])
        assert not error and status["budget_left"]["robot_commands"] == 20
        image = status["images"]["front"]
        content, error = core.call("view_images", {"paths": [image, "../escape.jpg"]})
        assert not error and [c["type"] for c in content] == ["text", "text", "image"]
        assert "escape" in content[0]["text"]
        content, error = core.call("robot", {"command": "observe"})  # third call: budget used up
        assert core.finished and robot.finished
        assert "tool calls is used up" in content[-1]["text"]
        content, error = core.call("robot", {"command": "status"})
        assert error and "over" in content[0]["text"]
        calls = [
            json.loads(line)["calls"] for line in (tmp_path / "t.jsonl").read_text().splitlines()
        ]
        assert calls == [1, 2, 3, 3]
    finally:
        server.shutdown()


def test_default_tool_budget_from_health(tmp_path):
    robot, _ = flange_session(tmp_path, max_steps=400, max_commands=40)
    server, url = serve(robot)
    try:
        assert T.ToolCore(T.RobotClient(url, "t"), tmp_path / "ws").max_tool_calls == 100
    finally:
        server.shutdown()


def test_workspace_image_stays_inside(tmp_path):
    (tmp_path / "obs").mkdir()
    (tmp_path / "obs" / "a.jpg").write_bytes(b"x")
    (tmp_path / "notes.txt").write_text("x")
    assert T.workspace_image(tmp_path, "obs/a.jpg") == (tmp_path / "obs" / "a.jpg").resolve()
    for bad in ("/etc/passwd", "../a.jpg", "notes.txt", "obs/missing.jpg", None):
        assert T.workspace_image(tmp_path, bad) is None


def test_mcp_server_lists_and_calls_tools():
    from scripts import e2e_mcp_server as M  # noqa: PLC0415

    class Core:
        def call(self, name, args):
            return [{"type": "text", "text": f"{name}:{args}"}], False

    requests = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2025-06-18"},
        },
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "robot", "arguments": {"command": "status"}},
        },
        {"jsonrpc": "2.0", "id": 4, "method": "nope"},
    ]
    out = io.StringIO()
    M.serve(Core(), io.StringIO("\n".join(json.dumps(r) for r in requests)), out)
    replies = [json.loads(line) for line in out.getvalue().splitlines()]
    assert [r["id"] for r in replies] == [1, 2, 3, 4]
    assert replies[0]["result"]["protocolVersion"] == "2025-06-18"
    assert [t["name"] for t in replies[1]["result"]["tools"]] == ["robot", "shell", "view_images"]
    assert replies[2]["result"]["content"][0]["text"] == "robot:{'command': 'status'}"
    assert replies[3]["error"]["code"] == -32601


def test_cli_commands_expose_only_benchmark_tools(tmp_path, monkeypatch):
    monkeypatch.setenv("XSTEER_CLAUDE_OAUTH_TOKEN", "sk-ant-oat01-test")
    monkeypatch.setattr(C, "codex_features", lambda: {"shell_tool", "multi_agent"})
    run = C.CLIRun("claude_code", "claude-opus-5-5", "high", "oauth", ["py", "mcp.py", "--x"],
                   "hello", tmp_path)  # fmt: skip
    dirs = C._state_dirs()
    try:
        argv, env = C.claude_command(run, dirs)
        assert argv[argv.index("--tools") + 1] == ""
        assert argv[argv.index("--allowedTools") + 1] == ",".join(C.CLAUDE_TOOLS)
        assert env["CLAUDE_CODE_OAUTH_TOKEN"] == "sk-ant-oat01-test"
        assert env["HOME"] == str(dirs["home"]) and "ANTHROPIC_API_KEY" not in env
        mcp = json.loads((dirs["root"] / "mcp.json").read_text())["mcpServers"]["xsteer"]
        assert [mcp["command"], *mcp["args"]] == ["py", "mcp.py", "--x"]

        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        argv, env = C.codex_command(
            C.CLIRun("codex", "gpt-6.2-astra", "high", "apikey", ["py", "mcp.py"], "hi", tmp_path),
            dirs,
        )
        disabled = [argv[i + 1] for i, a in enumerate(argv) if a == "--disable"]
        assert disabled == ["shell_tool", "multi_agent"]  # only names this Codex knows
        catalog = json.loads((dirs["config"] / "xsteer_model_catalog.json").read_text())
        assert catalog["models"][0]["slug"] == "gpt-6.2-astra"
        assert argv[-1] == "hi" and env["CODEX_HOME"] == str(dirs["config"])
    finally:
        import shutil  # noqa: PLC0415

        shutil.rmtree(dirs["root"])


class LenientIO(FlangeIO):
    def success_without_finish(self):
        return True


def test_success_without_finish_is_recorded_where_the_platform_has_it(tmp_path):
    def finish(path, io_cls):
        adapter = Arm()
        robot = E.RobotSession(
            adapter, ENTRY, 0, path, E.E2EConfig(max_steps=400), io=io_cls(adapter)
        )
        robot.start()
        robot.handle('finish reason="done"')
        return robot.outcome

    lenient, plain = finish(tmp_path / "a", LenientIO), finish(tmp_path / "b", FlangeIO)
    assert lenient.rubric["success_without_finish"] is True
    assert lenient.rubric["success_at_finish"] is False
    assert "success_without_finish" not in plain.rubric
    assert lenient.progress == plain.progress  # a verdict, not one of the task's checks
