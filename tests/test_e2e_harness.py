import json
import threading
import urllib.request

import numpy as np
import pytest

from xsteer.agents import e2e_harness as E
from xsteer.agents.robot_http import make_server
from xsteer.interface.policy_eval import ArmSpec, Embodiment, PolicyIO
from xsteer.platform import Capabilities, PlatformAdapter, PrivilegedState
from xsteer.schema.suite import PlanStep, Split, SuiteEntry, Track

START = np.r_[0.3, 0.0, 0.5, 0.0, 1.0, 0.0, 0.0]  # gripper pointing down


class Arm(PlatformAdapter):
    """An arm whose grasp point moves at most 1 cm per step towards the commanded pose."""

    name = "toyarm"
    capabilities = Capabilities(object_gt="none", has_expert=False, arms=["main"], cameras=["cam"])

    def reset(self, entry, seed):
        self.pose, self.opening, self.steps = START.copy(), 1.0, 0
        return self._obs()

    def step(self, action):
        target, opening = action[:7], action[7]
        delta = target[:3] - self.pose[:3]
        distance = np.linalg.norm(delta)
        self.pose[:3] += delta if distance <= 0.01 else delta / distance * 0.01
        self.pose[3:] = target[3:]
        self.opening += np.clip(opening - self.opening, -0.25, 0.25)
        self.steps += 1
        return self._obs()

    def _obs(self):
        return {
            "cam": np.full((8, 8, 3), self.steps % 255, np.uint8),
            "pose": self.pose.copy(),
            "opening": self.opening,
            "secret_object_pose": np.ones(7),
        }

    def noop_action(self):
        return np.r_[self.pose, self.opening]

    def frame(self):
        return self._obs()["cam"]

    def privileged_state(self):
        return PrivilegedState(t=self.steps, ee_pose={}, gripper={}, cameras={})

    def check_success(self, entry):
        return {"success": bool(self.pose[0] > 0.34 and self.opening < 0.1), "rubric": {}}


class ArmIO(PolicyIO):
    embodiment = Embodiment(
        arms=[ArmSpec(name="main", arm_dof=2, ee_dof=1)],
        cameras={"front": "cam"},
        action_types=["ee"],
        control_hz=20.0,
    )

    def standard_observation(self, obs):
        return {
            "images": {"front": obs["cam"]},
            "state": {"ee_pose": obs["pose"], "gripper": np.array([obs["opening"]])},
        }

    def action_from_standard(self, action):
        return np.r_[action["ee_pose"], action["gripper"]]


ENTRY = SuiteEntry(
    entry_id="toy-1",
    platform="toyarm",
    track=Track.INSTRUCT,
    split=Split.STANDARD,
    base_task="reach",
    task="reach",
    seeds=[0],
    instruction="Move right and close the gripper.",
    reference_plan=[PlanStep(subtask="reach", predicate="reached")],
)


def session(tmp_path, **config):
    adapter = Arm()
    config.setdefault("max_steps", 400)
    robot = E.RobotSession(
        adapter,
        ENTRY,
        0,
        tmp_path / "ws",
        E.E2EConfig(**config),
        io=ArmIO(adapter),
        log_path=tmp_path / "log.jsonl",
    )
    return robot, robot.start()


def test_start_publishes_readme_and_policy_observation_only(tmp_path):
    robot, reply = session(tmp_path)
    readme = (tmp_path / "ws" / "README.md").read_text()
    assert ENTRY.instruction in readme and "move_eef" in readme
    assert set(reply) == {"images", "state", "budget_left"}
    assert (tmp_path / "ws" / reply["images"]["front"]).exists()
    assert reply["state"]["ee_position_m"] == [0.3, 0.0, 0.5]
    # START is turned 180 deg about x: the gripper points along +x, the fingers close along y
    assert reply["state"]["ee_approach"] == [1.0, 0.0, 0.0]
    assert reply["state"]["ee_closing"] == [0.0, -1.0, 0.0]
    assert "ee_rpy_deg" not in reply["state"] and "ee_quat_wxyz" not in reply["state"]
    assert "secret" not in json.dumps(reply)
    assert reply["budget_left"] == {
        "robot_commands": 80,
        "motion_steps": 400,
        "motion_seconds": 20.0,
    }


def test_move_eef_runs_closed_loop_to_the_target(tmp_path):
    robot, _ = session(tmp_path, orientation="rpy")
    reply = robot.handle("move_eef x=0.36 z=0.47 yaw=30")
    assert reply["ok"] and reply["arrived"]
    assert reply["stopped_from_target"]["cm"] < 0.5
    assert reply["state"]["ee_position_m"] == pytest.approx([0.36, 0.0, 0.47], abs=0.005)
    assert reply["state"]["ee_rpy_deg"][2] == pytest.approx(30.0, abs=0.5)
    assert 7 <= reply["control_steps"] <= 12  # 6.7 cm at 1 cm per step, plus settling
    assert robot.commands_used == 1


def test_far_targets_are_rejected_without_moving(tmp_path):
    robot, _ = session(tmp_path)
    reply = robot.handle({"command": "move_eef", "args": {"x": 0.45}})
    assert not reply["ok"] and "0.150 m" in reply["error"]
    assert robot.step == 0 and robot.commands_used == 1
    assert robot.handle("move_eef")["error"].startswith("give a target")
    assert "unknown argument" in robot.handle("move_eef speed=1")["error"]
    assert "key=value" in robot.handle("move_eef x")["error"]


def test_gripper_finish_and_result(tmp_path):
    robot, _ = session(tmp_path)
    robot.handle("move_eef x=0.36")
    reply = robot.handle("move_eef gripper=close")
    assert reply["state"]["gripper_opening"] == 0.0
    assert robot.handle("status")["finished"] is False
    assert robot.commands_used == 2  # status is free
    end = robot.handle('finish reason="done"')
    assert end["episode_over"] and "success" not in end
    assert robot.outcome.success and robot.outcome.steps == robot.step
    assert robot.handle("observe")["error"].startswith("The episode is over")
    log = [json.loads(line) for line in (tmp_path / "log.jsonl").read_text().splitlines()]
    assert [entry["command"] for entry in log] == ["start", "move_eef", "move_eef", "finish"]


def test_budgets_end_the_episode(tmp_path):
    robot, _ = session(tmp_path, max_commands=2)
    robot.handle("observe")
    reply = robot.handle("observe")
    assert reply["episode_ended"]["episode_over"] and robot.finished
    assert robot.record.finish_reason.startswith("command budget")

    robot, _ = session(tmp_path / "b", max_steps=5)
    reply = robot.handle("move_eef x=0.39")
    assert reply["control_steps"] == 5 and not reply["arrived"]
    assert robot.finished and robot.record.finish_reason.startswith("motion")
    assert not robot.outcome.success


def test_http_server_with_token(tmp_path):
    robot, _ = session(tmp_path)
    done = []
    server = make_server(robot, token="t0k", on_finish=done.append)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}"

    def post(command, token="t0k"):
        request = urllib.request.Request(
            f"{url}/robot",
            data=json.dumps({"command": command}).encode(),
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request) as response:
            return json.loads(response.read())

    try:
        with pytest.raises(urllib.error.HTTPError):
            post("observe", token="wrong")
        assert post("move_eef x=0.33")["arrived"]
        assert post("finish")["episode_over"]
        assert done == [robot]
    finally:
        server.shutdown()


def test_rotation_helpers_round_trip():
    rng = np.random.default_rng(0)
    for _ in range(50):
        rpy = rng.uniform([-np.pi, -1.5, -np.pi], [np.pi, 1.5, np.pi])
        matrix = E.rpy_to_mat(rpy)
        np.testing.assert_allclose(E.rpy_to_mat(E.mat_to_rpy(matrix)), matrix, atol=1e-9)
        np.testing.assert_allclose(E.quat_to_mat(E.mat_to_quat(matrix)), matrix, atol=1e-9)


def test_cameras_are_skipped_during_moves_when_the_platform_allows(tmp_path):
    calls = []

    class QuietIO(ArmIO):
        def set_cameras(self, enabled):
            calls.append(enabled)

        def refresh_observation(self):
            calls.append("refresh")
            return self.adapter._obs()

    adapter = Arm()
    robot = E.RobotSession(
        adapter, ENTRY, 0, tmp_path, E.E2EConfig(max_steps=100), io=QuietIO(adapter)
    )
    robot.start()
    reply = robot.handle("move_eef x=0.32 gripper=close")
    assert calls == [False, True, "refresh"]
    assert reply["arrived"] and reply["state"]["gripper_opening"] == 0.0


class ReachArm(Arm):
    """One step moves the whole way to the target (RoboTwin's take_action), up to `reach` of it."""

    reach = 1.0

    def step(self, action):
        self.pose[:3] += self.reach * (action[:3] - self.pose[:3])
        self.pose[3:] = action[3:7]
        self.opening = float(action[7])
        self.steps += 1
        return self._obs()


class ReachIO(ArmIO):
    embodiment = Embodiment(
        arms=[ArmSpec(name="main", arm_dof=2, ee_dof=1)],
        cameras={"front": "cam"},
        action_types=["ee"],
    )
    steps_reach_target = True

    def describe_last_move(self):
        reach = self.adapter.reach
        return None if reach == 1.0 else {"main": {"reached": reach, "stopped_by": "joint limit"}}


def reach_session(tmp_path, reach=1.0):
    adapter = ReachArm()
    adapter.reach = reach
    robot = E.RobotSession(
        adapter, ENTRY, 0, tmp_path / "ws", E.E2EConfig(max_steps=50), io=ReachIO(adapter)
    )
    return robot, robot.start()


def test_reach_platform_moves_in_one_step_and_counts_steps(tmp_path):
    robot, reply = reach_session(tmp_path)
    readme = (tmp_path / "ws" / "README.md").read_text()
    assert "duration" not in readme and "50 motion steps" in readme
    assert reply["budget_left"] == {"robot_commands": 80, "motion_steps": 50}
    reply = robot.handle("move_eef x=0.36 gripper=close")
    # One move; the gripper steps until its opening stops changing: this fake gripper jumps
    # at once, so one step changes it and the next confirms it.
    assert reply["arrived"] and reply["control_steps"] == 3
    assert "reach_limit" not in reply
    assert robot.handle("move_eef x=0.3 duration=1")["ok"] is False


class LaggingGripperIO(ReachIO):
    """Like RoboTwin: the observation shows the gripper command, the fingers follow slowly."""

    def __init__(self, adapter):
        super().__init__(adapter)
        self.fingers = 1.0

    def action_from_standard(self, action):
        command = float(action["gripper"][0])
        self.fingers += float(np.clip(command - self.fingers, -0.4, 0.4))
        return super().action_from_standard(action)

    def measured_gripper(self):
        return {"main": self.fingers}


def test_gripper_waits_for_the_measured_opening(tmp_path):
    adapter = ReachArm()
    adapter.reach = 1.0
    io = LaggingGripperIO(adapter)
    robot = E.RobotSession(adapter, ENTRY, 0, tmp_path / "ws", E.E2EConfig(max_steps=50), io=io)
    robot.start()
    reply = robot.handle("move_eef gripper=close")
    # 1.0 -> 0.6 -> 0.2 -> 0.0, then one step to see it stopped.
    assert reply["control_steps"] == 4 and io.fingers == 0.0
    assert reply["state"]["gripper_opening"] == 0.0


class WindowArm(ReachArm):
    """Success needs the gripper closed at the goal for 3 steps in a row (a settle window)."""

    def __init__(self):
        super().__init__()
        self.held = 0

    def step(self, action):
        obs = super().step(action)
        self.held = self.held + 1 if super().check_success(None)["success"] else 0
        return obs

    def check_success(self, entry):
        return {"success": self.held >= 3, "rubric": {}}


class SettlingIO(ReachIO):
    settle_steps_after_finish = 3


def test_finish_holds_still_for_the_success_window(tmp_path):
    for io_class, success in ((ReachIO, False), (SettlingIO, True)):
        adapter = WindowArm()
        robot = E.RobotSession(
            adapter, ENTRY, 0, tmp_path / io_class.__name__, E.E2EConfig(max_steps=50),
            io=io_class(adapter),
        )  # fmt: skip
        robot.start()
        robot.handle("move_eef x=0.36 gripper=close")  # 1 move + 2 gripper steps
        commands = robot.commands_used
        robot.handle("finish")
        assert robot.outcome.success is success
        assert robot.outcome.rubric["settle_steps"] == (3 if success else 0)
        assert robot.commands_used == commands  # finish and the settle steps are free


def test_reach_platform_reports_a_partly_reachable_line(tmp_path):
    robot, _ = reach_session(tmp_path, reach=0.5)
    reply = robot.handle("move_eef x=0.38")
    assert not reply["arrived"] and reply["control_steps"] == robot.config.reach_attempts
    assert reply["reach_limit"].startswith("the straight line to the target leaves")


class EndsOnSuccessIO(ArmIO):
    """Like RoboDojo / RoboTwin: the platform ends the episode once its own check succeeds,
    unless the harness steps inside continue_after_success."""

    def __init__(self, adapter):
        super().__init__(adapter)
        self.ended = False
        self.holding = False

    def continue_after_success(self):
        io = self

        class Hold:
            def __enter__(self):
                io.holding = True

            def __exit__(self, *exc):
                io.holding = False

        return Hold()

    def action_from_standard(self, action):
        if not self.holding:
            self.ended = True  # only a step outside the hook may let the platform end
        return super().action_from_standard(action)

    def episode_over(self):
        return self.ended


def test_success_is_latched_and_never_ends_the_episode(tmp_path):
    adapter = Arm()
    robot = E.RobotSession(
        adapter, ENTRY, 0, tmp_path / "ws", E.E2EConfig(max_steps=400), io=EndsOnSuccessIO(adapter)
    )
    robot.start()
    reply = robot.handle("move_eef x=0.36 gripper=close")  # task solved during this move
    assert robot.first_success_step is not None
    assert "episode_ended" not in reply and not robot.finished and not robot.io.ended
    assert "success" not in json.dumps(reply)
    robot.handle("move_eef gripper=open")  # undone afterwards: the first success still counts
    robot.handle("finish")
    assert robot.outcome.success
    assert robot.outcome.rubric["success_at_finish"] is False
    assert robot.outcome.rubric["first_success_step"] == robot.first_success_step


def test_platform_end_is_named_as_such(tmp_path):
    class Over(ArmIO):
        def episode_over(self):
            return True

    adapter = Arm()
    robot = E.RobotSession(
        adapter, ENTRY, 0, tmp_path / "ws", E.E2EConfig(max_steps=400), io=Over(adapter)
    )
    robot.start()
    robot.handle("observe")
    assert robot.record.finish_reason == "the platform ended the episode (automatic)"


def test_result_row_takes_the_models_cost():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "e2e_run.py"
    spec = importlib.util.spec_from_file_location("e2e_run", path)
    run = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run)
    claude = {
        "num_turns": 86,
        "usd": 1.83,
        "usage": {
            "input_tokens": 154,
            "cache_creation_input_tokens": 76132,
            "cache_read_input_tokens": 3052114,
            "output_tokens": 30270,
        },
    }
    assert run.model_cost("claude_code", claude, {"calls": 44, "wall_s": 482.3}) == {
        "calls": 86,
        "input_tokens": 154 + 76132 + 3052114,
        "output_tokens": 30270,
        "usd": 1.83,
        "wall_s": 482.3,
    }
    codex = {"tool_calls": 50, "usage": {"input_tokens": 900, "cached_input_tokens": 800}}
    cost = run.model_cost("codex", codex, {"wall_s": 10.0})
    assert cost["calls"] == 50 and cost["input_tokens"] == 900 and cost["usd"] == 0.0


class ContactIO(ReachIO):
    """Reports an obstacle contact whenever the arm goes past x = 0.37."""

    def __init__(self, adapter):
        super().__init__(adapter)
        self.pending = {}

    def action_from_standard(self, action):
        if float(action["ee_pose"][0]) > 0.37:
            self.pending = {"fl_link8": 5, "fl_link4": 2}
        return super().action_from_standard(action)

    def obstacle_contacts(self):
        found, self.pending = self.pending, {}
        return found

    @staticmethod
    def body_part(name):
        return "gripper" if name.endswith(("6", "7", "8")) else "arm"


def test_obstacle_contacts_are_logged_but_not_told(tmp_path):
    adapter = ReachArm()
    robot = E.RobotSession(
        adapter, ENTRY, 0, tmp_path / "ws", E.E2EConfig(max_steps=50), io=ContactIO(adapter),
        log_path=tmp_path / "log.jsonl",
    )  # fmt: skip
    robot.start()
    clear = robot.handle("move_eef x=0.36")
    hit = robot.handle("move_eef x=0.38")
    robot.handle("finish")
    assert "obstacle" not in json.dumps(clear) + json.dumps(hit)
    log = [json.loads(line) for line in (tmp_path / "log.jsonl").read_text().splitlines()]
    assert "obstacle_contacts" not in log[1]
    assert log[2]["obstacle_contacts"] == {"arm": {"fl_link4": 2}, "gripper": {"fl_link8": 5}}
    summary = robot.obstacle_summary
    assert summary["has_obstacles"] and summary["first_command"] == 2
    assert summary["first_parts"] == ["arm", "gripper"]
    assert summary["steps_by_part"] == {"arm": 2, "gripper": 5}


def test_every_reply_opens_with_the_budget_and_warns_when_low(tmp_path):
    robot, _ = session(tmp_path, max_steps=24, max_commands=8)
    reply = robot.handle("observe")
    assert next(iter(reply)) == "budget"
    assert reply["budget"] == "24 of 24 motion steps left (100%, 1.2 s); 7 of 8 robot commands left"
    assert "budget_warning" not in reply
    reply = robot.handle("move_eef x=0.36")  # about 8 steps
    assert reply["budget"].startswith(f"{24 - robot.step} of 24 motion steps left")
    assert "budget_warning" not in reply
    reply = robot.handle("move_eef x=0.3 z=0.45")
    assert robot.step >= 18 and "motion budget low" in reply["budget_warning"]
    assert "up to 80" in reply["budget_warning"]  # one 4 s move at 20 Hz
    assert next(iter(robot.handle("status"))) == "budget"
    robot.handle("finish")
    assert "budget" not in robot.handle("status")  # nothing left to plan once it is over
    assert "starts with what is left" in robot.readme()


def test_replay_records_every_control_step(tmp_path):
    from xsteer.agents.e2e_replay import load

    adapter = Arm()
    robot = E.RobotSession(
        adapter,
        ENTRY,
        0,
        tmp_path / "ws",
        E.E2EConfig(max_steps=400),
        io=ArmIO(adapter),
        replay_dir=tmp_path / "replay",
    )
    robot.start()
    robot.handle("move_eef x=0.36 gripper=close")
    robot.handle("observe")
    robot.handle("finish")
    assert robot.close_replay() == tmp_path / "replay"
    meta, steps = load(tmp_path / "replay")
    assert len(steps["step"]) == robot.step and list(steps["step"]) == list(
        range(1, robot.step + 1)
    )
    assert steps["native"].shape == (robot.step, 8) and steps["target"].shape == (robot.step, 8)
    assert set(steps["command"]) == {1}  # all motion belongs to the first robot command
    assert steps["success"][-1] and not steps["success"][0]
    assert [c["command"] for c in meta["commands"]] == ["start", "move_eef", "observe", "finish"]
    move = meta["commands"][1]
    assert (move["start"], move["end"]) == (0, robot.step)
    from xsteer.agents.e2e_replay import command_text

    assert command_text(meta, 1).startswith("move_eef x=0.36")
    assert meta["success"] is True and meta["entry_id"] == ENTRY.entry_id
    assert not (tmp_path / "ws" / "replay").exists()  # nothing of it in the agent's workspace


def test_a_rerun_sets_the_earlier_attempt_aside(tmp_path):
    from xsteer.agents.robot_http import set_aside

    episode = tmp_path / "agent" / "toy-1__0"
    (episode / "workspace" / "obs").mkdir(parents=True)
    (episode / "workspace" / "obs" / "s00010_move_eef_front.jpg").write_bytes(b"old")
    log = tmp_path / "commands" / "toy-1__0.jsonl"
    log.parent.mkdir()
    log.write_text("{}\n")
    assert set_aside(tmp_path / "missing") is None
    moved = set_aside(episode)
    assert moved.name.startswith("toy-1__0.prev-") and not episode.exists()
    assert (moved / "workspace" / "obs" / "s00010_move_eef_front.jpg").read_bytes() == b"old"
    assert set_aside(log).name.startswith("toy-1__0.jsonl.prev-") and not log.exists()


def test_a_simulator_failure_ends_the_episode_as_infrastructure(tmp_path):
    class Breaks(Arm):
        def step(self, action):
            if self.steps >= 5:
                raise ValueError("executing action in terminated episode")
            return super().step(action)

    adapter = Breaks()
    robot = E.RobotSession(
        adapter, ENTRY, 0, tmp_path / "ws", E.E2EConfig(max_steps=400), io=ArmIO(adapter)
    )
    robot.start()
    finished = []
    server = make_server(robot, token="t", on_finish=finished.append)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/robot"

        def post(command):
            request = urllib.request.Request(
                url, data=json.dumps({"command": command}).encode(), method="POST"
            )
            request.add_header("Authorization", "Bearer t")
            with urllib.request.urlopen(request, timeout=30) as response:
                return json.loads(response.read())

        reply = post("move_eef x=0.39")
        assert (
            reply["ok"] is False and reply["episode_over"] and "simulator failed" in reply["error"]
        )
        assert robot.finished and robot.record.finish_reason.startswith(
            "infrastructure: ValueError"
        )
        assert finished == [robot]  # the result is recorded once, as for any other ending
        assert post("observe")["error"].startswith("The episode is over")
    finally:
        server.shutdown()


def test_api_failures_mark_the_episode_invalid_not_failed():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "e2e_run.py"
    spec = importlib.util.spec_from_file_location("e2e_run", path)
    run = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run)
    limit = "You've hit your session limit · resets 5:10am (UTC)"
    assert run.infra_failure("claude_code", {"is_error": True, "final_text": limit}) == limit
    assert run.infra_failure("claude_code", {"is_error": False, "final_text": "done"}) is None
    failed = {"errors": [{"type": "turn.failed", "error": {"message": "usage limit"}}]}
    assert run.infra_failure("codex", failed) == "usage limit"
    assert run.infra_failure("codex", {"errors": []}) is None


# ---------------------------------------------------------------------- mobile base, torso


class MobileArm(Arm):
    """Toy arm on a wheeled base with a torso lift. A wall stops the base at world y = 0.3, and
    the torso sinks 1 mm per step unless commanded (like a controller that re-anchors)."""

    def reset(self, entry, seed):
        self.base, self.torso = np.zeros(3), 0.0  # x, y, yaw (world); lift height
        return super().reset(entry, seed)

    def step(self, action):
        forward, left, turn = np.clip(action[8:11], -1, 1)
        c, s = np.cos(self.base[2]), np.sin(self.base[2])
        self.base[:2] += 0.025 * np.array([c * forward - s * left, s * forward + c * left])
        self.base[1] = min(self.base[1], 0.3)
        self.base[2] += 0.045 * turn
        self.torso = float(np.clip(self.torso + np.clip(action[11], -0.025, 0.025) - 0.001, 0, 0.3))
        return super().step(action[:8])

    def noop_action(self):
        return np.r_[super().noop_action(), np.zeros(4)]


class MobileArmIO(ArmIO):
    def action_from_standard(self, action):
        return np.r_[action["ee_pose"], action["gripper"], np.zeros(4)]

    def mobility_limits(self):
        return {"torso_range_m": (0.0, 0.3)}

    def mobility_state(self):
        return {
            "base_xy": self.adapter.base[:2].copy(),
            "base_yaw": float(self.adapter.base[2]),
            "torso_m": self.adapter.torso,
        }

    def with_mobility(self, native, base=None, torso=None):
        native = np.asarray(native, dtype=float).copy()
        if base is not None:
            native[8:11] = base
        if torso is not None:
            native[11] = torso
        return native


def mobile_session(tmp_path, **config):
    adapter = MobileArm()
    config.setdefault("max_steps", 2000)
    robot = E.RobotSession(
        adapter, ENTRY, 0, tmp_path / "ws", E.E2EConfig(**config), io=MobileArmIO(adapter)
    )
    return robot, robot.start()


def test_mobility_commands_are_offered_only_with_the_hooks(tmp_path):
    robot, reply = mobile_session(tmp_path)
    assert robot.mobile and "move_base" in robot.readme() and "torso height" in robot.readme()
    assert reply["base"] == {"x_m": 0.0, "y_m": 0.0, "yaw_deg": 0.0, "torso_height_m": 0.0}
    plain, _ = session(tmp_path / "plain")
    assert not plain.mobile and "move_base" not in plain.readme()
    assert plain.handle("move_base forward=0.1")["error"].startswith("unknown command")
    off, _ = mobile_session(tmp_path / "off", mobility=False)
    assert not off.mobile and off.handle("torso height=0.1")["ok"] is False


def test_move_base_reaches_a_relative_pose(tmp_path):
    robot, _ = mobile_session(tmp_path)
    reply = robot.handle("move_base forward=0.4 left=-0.2 turn=90")
    assert reply["arrived"] and reply["stopped_because"] == "arrived"
    assert reply["moved"]["forward_m"] == pytest.approx(0.4, abs=0.01)
    assert reply["moved"]["turn_deg"] == pytest.approx(90, abs=1)
    # The second move is relative to the new heading: "forward" now points along world +y.
    reply = robot.handle("move_base forward=0.2")
    assert reply["arrived"]
    assert reply["base"]["x_m"] == pytest.approx(0.4, abs=0.015)
    assert reply["base"]["y_m"] == pytest.approx(0.0, abs=0.015)
    assert reply["base"]["yaw_deg"] == pytest.approx(90, abs=1)


def test_move_base_reports_a_blocked_base_and_rejects_far_moves(tmp_path):
    robot, _ = mobile_session(tmp_path)
    reply = robot.handle("move_base left=0.6")
    assert not reply["arrived"] and reply["stopped_because"].startswith("blocked")
    assert reply["moved"]["left_m"] == pytest.approx(0.3, abs=0.01)
    assert reply["control_steps"] < 60  # gives up after a second without progress
    before = robot.step
    for command in ("move_base forward=1.2", "move_base turn=120", "move_base", "move_base up=1"):
        assert robot.handle(command)["ok"] is False
    assert robot.step == before


def test_torso_moves_and_is_held_during_other_commands(tmp_path):
    robot, _ = mobile_session(tmp_path)
    reply = robot.handle("torso height=0.2")
    assert reply["arrived"] and reply["base"]["torso_height_m"] == pytest.approx(0.2, abs=0.003)
    assert robot.handle("torso height=0.5")["ok"] is False
    robot.handle("move_eef x=0.36")
    reply = robot.handle("move_base forward=0.1")
    assert reply["base"]["torso_height_m"] == pytest.approx(0.2, abs=0.003)


def test_a_per_episode_instruction_from_the_platform_wins(tmp_path):
    adapter = Arm()
    adapter.episode_instruction = "Move right to the marked spot and close the gripper."
    robot = E.RobotSession(
        adapter,
        ENTRY,
        0,
        tmp_path / "ws",
        E.E2EConfig(max_steps=50),
        io=ArmIO(adapter),
        log_path=tmp_path / "log.jsonl",
    )
    robot.start()
    readme = (tmp_path / "ws" / "README.md").read_text()
    assert adapter.episode_instruction in readme and ENTRY.instruction not in readme
