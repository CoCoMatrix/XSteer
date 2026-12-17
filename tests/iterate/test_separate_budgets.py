"""The finite information quota is independent of robot actions and survives restarts."""

from unittest.mock import Mock

import pytest

from xsteer.agents.e2e_tools import ToolCore, information_request


def test_reconnection_and_exhaustion(tmp_path):
    robot = Mock()
    robot.command.side_effect = lambda cmd: {"ok": True, "episode_over": cmd.startswith("finish")}
    args = (robot, tmp_path, 9, tmp_path / "events.jsonl")
    meter = ToolCore(*args, max_information_calls=2)
    meter.call("robot", {"command": "status"})
    meter.call("view_images", {"paths": []})  # invalid queries also count
    meter = ToolCore(*args, max_information_calls=2)
    _, err = meter.call("robot", {"command": "observe"})
    assert err and not meter.finished and meter.information_refusals == 1
    assert meter.call("robot", {"command": "move_eef z=0.4"})[1] is False
    assert meter.information_calls == 2 and meter.calls == 4
    meter.call("robot", {"command": "finish"})
    assert meter.finished
    assert [a.args[0] for a in robot.command.call_args_list] == [
        "status",
        "move_eef z=0.4",
        "finish",
    ]


def test_denial_loop_eventually_stops(tmp_path):
    robot = Mock()
    robot.command.return_value = {"ok": True}
    meter = ToolCore(robot, tmp_path, 5, max_information_calls=1)
    for _ in range(10):
        meter.call("robot", {"command": "status"})
    assert meter.finished and meter.calls == 5 and meter.information_calls == 1
    assert meter.information_refusals == 4
    assert len(robot.command.call_args_list) == 2


@pytest.mark.parametrize("command", ["move_eef z=1", "'move_base' left=-1", "torso", "done"])
def test_actions_keep_their_robot_budget(command):
    assert not information_request("robot", {"command": command})


@pytest.mark.parametrize(
    "name,command",
    [
        ("robot", "help"),
        ("robot", "observe"),
        ("robot", "status"),
        ("shell", "move_eef x=1"),
        ("view_images", ""),
    ],
)
def test_read_requests_use_their_own_budget(name, command):
    assert information_request(name, {"command": command})
