import json
from pathlib import Path

import numpy as np
import pytest

from xsteer.conventions import INTERFACE_VERSION
from xsteer.interface.policy_eval import (
    OBS_FORMAT,
    ArmSpec,
    Embodiment,
    EvalConfig,
    LocalTransport,
    PlannerModel,
    PolicyIO,
    PolicyModel,
    RemoteS1,
    RemoteS2,
    build_observation,
    load_policy_io,
    run_episode,
    validate_action,
)
from xsteer.platform import Capabilities, PlatformAdapter, PrivilegedState
from xsteer.schema.command import S1Capabilities, TextLevel
from xsteer.schema.suite import Suite, SuiteEntry

ONE_ARM = Embodiment(
    arms=[ArmSpec(name="main", arm_dof=2, ee_dof=1)],
    cameras={"front": "native_front"},
    action_types=["joint", "ee"],
)
DUAL_ARM = Embodiment(
    arms=[ArmSpec(name=arm, arm_dof=6, ee_dof=1) for arm in ("left", "right")],
    cameras={"head": "head_camera"},
    action_types=["joint"],
)


def make_entry(**overrides):
    fields = dict(
        entry_id="toy_spatial_left",
        platform="toy",
        track="instruct",
        split="spatial",
        base_task="Reach",
        task="ReachLeft",
        factor="target",
        seeds=[3, 4],
        instruction="reach the left target",
        reference_plan=[{"subtask": "reach", "predicate": "at_target"}],
    )
    fields.update(overrides)
    return SuiteEntry(**fields)


class ToyAdapter(PlatformAdapter):
    """A 2-joint arm that succeeds once joint 0 exceeds 1.0."""

    name = "toy"
    capabilities = Capabilities(
        object_gt="none", has_expert=False, arms=["main"], cameras=["front"]
    )

    def __init__(self):
        self.q = np.zeros(2)
        self.gripper = 1.0
        self.steps = []

    def reset(self, entry, seed):
        self.q = np.zeros(2)
        self.steps = []
        return self._obs()

    def _obs(self):
        return {"cam": np.full((8, 8, 3), 100, np.uint8), "q": self.q.copy(), "g": self.gripper}

    def step(self, action):
        action = np.asarray(action)
        assert action.shape == (3,)
        self.q, self.gripper = action[:2].copy(), float(action[2])
        self.steps.append(action)
        return self._obs()

    def noop_action(self):
        return np.r_[self.q, self.gripper]

    def frame(self):
        return self._obs()["cam"]

    def privileged_state(self):
        return PrivilegedState(t=len(self.steps), ee_pose={}, gripper={}, cameras={})

    def check_success(self, entry):
        reached = bool(self.q[0] > 1.0)
        return {"success": reached, "rubric": {"reached": reached, "closed": self.gripper < 0.5}}


class ToyIO(PolicyIO):
    embodiment = ONE_ARM

    def standard_observation(self, obs):
        return {
            "images": {"front": obs["cam"]},
            "state": {"joint_pos": obs["q"], "gripper": np.array([obs["g"]])},
        }

    def action_from_standard(self, action):
        return np.r_[action["joint_pos"], action["gripper"]]


def run(adapter, s1, max_steps, s2=None, **config):
    return run_episode(
        adapter,
        make_entry(),
        3,
        RemoteS1(LocalTransport(s1)),
        EvalConfig(max_steps=max_steps, **config),
        RemoteS2(LocalTransport(s2)) if s2 else None,
        ToyIO(adapter),
    )


class Creep(PolicyModel):
    """Moves joint 0 forward by `speed` per step, in chunks of 4."""

    def __init__(self, config):
        super().__init__(config)
        self.seen = []
        self.resets = 0

    def reset(self):
        self.resets += 1

    def act(self, obs):
        self.seen.append(obs)
        q = obs["state"]["joint_pos"]
        speed = self.config.get("speed", 0.1)
        return [{"joint_pos": q + [speed * (i + 1), 0.0], "gripper": [1.0]} for i in range(4)]


class Planner(PlannerModel):
    def __init__(self, config):
        super().__init__(config)
        self.contexts = []

    def reset(self, task_context):
        self.contexts.append(task_context)

    def plan(self, obs, history):
        command = {
            "t": obs["step"],
            "trigger": "start" if not history else "interval",
            "text": {"level": "subtask", "content": f"subtask {len(history)}"},
        }
        if self.config.get("canvas"):
            command["canvas"] = {"camera": "native_front", "box": [0.1, 0.1, 0.5, 0.5]}
            if self.config.get("contact"):
                command["canvas"]["contact"] = [[0.3, 0.3]]
        if self.config.get("goal_image"):
            command["reference"] = {"goal_image": self.config["goal_image"]}
        return command


def test_validate_action_detects_type_and_rejects_bad_actions():
    kind, action = validate_action({"joint_pos": [0, 1], "gripper": [0.5]}, ONE_ARM)
    assert kind == "joint" and action["joint_pos"].dtype == np.float64
    kind, _ = validate_action({"ee_pose": np.r_[0, 0, 0, 1, 0, 0, 0], "gripper": [1]}, ONE_ARM)
    assert kind == "ee"
    bad = [
        {"joint_pos": [0, 1]},  # gripper missing
        {"joint_pos": [0, 1, 2], "gripper": [0]},  # wrong dim
        {"joint_pos": [0, np.nan], "gripper": [0]},
        {"joint_pos": [0, 1], "gripper": [1.5]},  # opening outside [0, 1]
        {"joint_pos": [0, 1], "gripper": [0], "ee_pose": np.zeros(7)},  # mixed types
        {"left_joint_pos": [0, 1], "left_gripper": [0]},  # prefix on a single arm
    ]
    for action in bad:
        with pytest.raises(ValueError):
            validate_action(action, ONE_ARM)


def test_dual_arm_keys_are_prefixed():
    action = {
        f"{arm}_{key}": np.zeros(6 if key == "joint_pos" else 1)
        for arm in ("left", "right")
        for key in ("joint_pos", "gripper")
    }
    assert validate_action(action, DUAL_ARM)[0] == "joint"
    assert DUAL_ARM.standard_camera("head_camera") == "head"


def test_observation_is_standard_and_rejects_privileged_keys():
    adapter = ToyAdapter()
    io = ToyIO(adapter)
    obs = build_observation(io, adapter.reset(make_entry(), 3), step=0, instruction="go")
    assert obs["format"] == OBS_FORMAT and obs["platform"] == "toy"
    assert obs["instruction"] == "go" and obs["steer"] is None
    assert set(obs["images"]) == {"front"} and set(obs["state"]) == {"joint_pos", "gripper"}

    io.standard_observation = lambda o: {
        "images": {"front": o["cam"]},
        "state": {"joint_pos": o["q"], "gripper": [1.0], "object_pose": np.zeros(7)},
    }
    with pytest.raises(ValueError, match="non-standard state key"):
        build_observation(io, adapter.reset(make_entry(), 3), step=0, instruction="go")


def test_platforms_without_policy_io_are_reported():
    with pytest.raises(NotImplementedError, match="no policy_io.py"):
        load_policy_io(ToyAdapter())


def test_run_episode_stops_on_success_and_reports_progress():
    model = Creep({"speed": 0.1})
    outcome = run(ToyAdapter(), model, max_steps=100)
    # q0 passes 1.0 after 11 steps; success is checked after each 4-step chunk.
    assert outcome.success and outcome.steps == 12 and outcome.s1_calls == 3
    assert outcome.progress == 0.5 and model.resets == 1
    assert [obs["step"] for obs in model.seen] == [0, 4, 8]
    assert all(obs["instruction"] == "reach the left target" for obs in model.seen)


def test_run_episode_respects_the_step_budget():
    adapter = ToyAdapter()
    outcome = run(adapter, Creep({"speed": 0.01}), max_steps=6)
    assert not outcome.success and outcome.steps == 6 == len(adapter.steps)


def test_s2_commands_reach_s1_and_are_checked_against_capabilities():
    s1, s2 = Creep({"speed": 0.01}), Planner({})
    s1.capabilities = S1Capabilities(accepts={"text"})
    outcome = run(ToyAdapter(), s1, max_steps=16, s2=s2, s2_interval=8)
    assert [c.trigger for c in outcome.commands] == ["start", "interval"]
    assert [c.t for c in outcome.commands] == [0, 8] and outcome.s2_calls == 2
    assert s2.contexts == [{"instruction": "reach the left target", "platform": "toy"}]
    assert [obs["instruction"] for obs in s1.seen] == [
        "subtask 0",
        "subtask 0",
        "subtask 1",
        "subtask 1",
    ]
    assert s1.seen[0]["steer"]["text"]["level"] == "subtask"

    # The default S1 reads task-level text only, so a subtask command is refused.
    with pytest.raises(ValueError, match="text level"):
        run(ToyAdapter(), Creep({}), max_steps=8, s2=Planner({}))


def test_canvas_commands_carry_the_rendered_jpeg():
    pytest.importorskip("PIL")
    s1 = Creep({"speed": 0.01})
    s1.capabilities = S1Capabilities(accepts={"text", "canvas"})
    run(ToyAdapter(), s1, max_steps=4, s2=Planner({"canvas": True}))
    canvas = s1.seen[0]["steer"]["canvas"]
    assert canvas["camera"] == "native_front" and canvas["image_jpeg"][:2] == b"\xff\xd8"
    assert set(canvas["element_jpegs"]) == {"box"}


def test_canvas_elements_are_each_mark_drawn_alone():
    pytest.importorskip("PIL")
    from PIL import Image

    from xsteer.primitives.canvas import canvas_jpeg
    from xsteer.schema import CanvasSlot

    s1 = Creep({"speed": 0.01})
    s1.capabilities = S1Capabilities(accepts={"text", "canvas"})
    run(ToyAdapter(), s1, max_steps=4, s2=Planner({"canvas": True, "contact": True}))
    obs = s1.seen[0]
    canvas = obs["steer"]["canvas"]
    assert set(canvas["element_jpegs"]) == {"box", "contact"}
    (frame,) = obs["images"].values()
    for kind, value in (("box", (0.1, 0.1, 0.5, 0.5)), ("contact", [(0.3, 0.3)])):
        alone = CanvasSlot(camera="native_front", **{kind: value})
        assert canvas["element_jpegs"][kind] == canvas_jpeg(Image.fromarray(frame), alone)


def test_goal_image_bytes_reach_s1_but_not_the_records():
    s1 = Creep({"speed": 0.01})
    s1.capabilities = S1Capabilities(accepts={"text", "reference"})
    outcome = run(ToyAdapter(), s1, max_steps=4, s2=Planner({"goal_image": b"\x89PNG fake"}))
    assert s1.seen[0]["steer"]["reference"]["goal_image"] == b"\x89PNG fake"
    assert outcome.commands[0].reference.goal_image == b"\x89PNG fake"
    assert "goal_image" not in outcome.commands[0].model_dump(mode="json")["reference"]


def test_demo_policy_loads_and_holds_still():
    pytest.importorskip("yaml")
    from xsteer.serving.load import load_model, parse_overrides

    adapter = ToyAdapter()
    outcome = run(adapter, load_model("demo", parse_overrides(["chunk_size=3"])), max_steps=9)
    assert not outcome.success and outcome.steps == 9 and outcome.s1_calls == 3
    np.testing.assert_array_equal(adapter.steps[-1], [0, 0, 1])


def test_codec_round_trips_arrays():
    pytest.importorskip("msgpack")
    from xsteer.serving.codec import pack, unpack

    data = {"a": np.arange(6, dtype=np.float32).reshape(2, 3), "b": np.uint8(7), "c": [b"x", 1]}
    back = unpack(pack(data))
    assert back["a"].dtype == np.float32 and back["a"].shape == (2, 3)
    assert back["a"].flags.writeable
    np.testing.assert_array_equal(back["a"], data["a"])
    assert back["b"] == 7 and back["c"] == [b"x", 1]


def test_policy_server_and_client_match_local_runs():
    pytest.importorskip("msgpack")
    pytest.importorskip("websockets")
    from xsteer.serving.client import PolicyCallError, PolicyClient
    from xsteer.serving.server import PolicyServer

    model = Creep({"speed": 0.1})
    model.capabilities = S1Capabilities(accepts={"text", "canvas"})
    server = PolicyServer(model, host="127.0.0.1", port=0)
    server.start_in_thread()
    try:
        with PolicyClient("127.0.0.1", server.port, connect_timeout_s=10) as client:
            s1 = RemoteS1(client)
            assert s1.capabilities.accepts == {"text", "canvas"}
            adapter = ToyAdapter()
            config = EvalConfig(max_steps=100)
            remote = run_episode(adapter, make_entry(), 3, s1, config, io=ToyIO(adapter))
            with pytest.raises(PolicyCallError, match="not served"):
                client.call("update_obs", {})
            # The connection survives a failed call.
            assert client.call("reset") is None
    finally:
        server.shutdown()
    local = run(ToyAdapter(), Creep({"speed": 0.1}), max_steps=100)
    assert (remote.success, remote.steps, remote.s1_calls) == (
        local.success,
        local.steps,
        local.s1_calls,
    )
    assert model.seen[0]["images"]["front"].dtype == np.uint8


def test_evaluate_writes_results_and_resumes(tmp_path, monkeypatch):
    pytest.importorskip("yaml")
    import xsteer.evaluate as evaluate

    suite_path = tmp_path / "suite.json"
    suite = Suite(suite_version="dev", platform="toy", entries=[make_entry()])
    suite_path.write_text(suite.model_dump_json())
    monkeypatch.setattr(evaluate, "_load_adapter", lambda platform: ToyAdapter())
    monkeypatch.setattr(evaluate, "load_policy_io", ToyIO)
    argv = ["--platform", "toy", "--suite", str(suite_path), "--s1-policy", "demo"]
    argv += ["--max-steps", "8", "--run-id", "t", "--output", str(tmp_path / "run")]
    assert evaluate.main(argv) == 0
    results = tmp_path / "run/results.jsonl"
    rows = [json.loads(line) for line in results.read_text().splitlines()]
    assert [(r["entry_id"], r["seed"], r["success"]) for r in rows] == [
        ("toy_spatial_left", 3, False),
        ("toy_spatial_left", 4, False),
    ]
    assert rows[0]["system"] == {"s1": "demo"}
    assert rows[0]["interface_version"] == INTERFACE_VERSION
    assert evaluate.main(argv) == 0  # resume: nothing new
    assert len(results.read_text().splitlines()) == 2


def test_robotwin_policy_io():
    from platforms.robotwin.policy_io import RoboTwinPolicyIO

    io = RoboTwinPolicyIO(ToyAdapter())
    rgb = np.zeros((4, 4, 3), np.uint8)
    native = {
        "observation": {"head_camera": {"rgb": rgb}, "left_camera": {"rgb": rgb}},
        "joint_action": {
            "left_arm": list(range(6)),
            "left_gripper": 0.2,
            "right_arm": list(range(6, 12)),
            "right_gripper": 0.9,
        },
    }
    obs = build_observation(io, native, step=0, instruction="x")
    assert set(obs["images"]) == {"head", "left_wrist"}
    np.testing.assert_array_equal(obs["state"]["right_joint_pos"], range(6, 12))
    _, action = validate_action(dict(obs["state"]), io.embodiment)
    np.testing.assert_array_equal(
        io.action_from_standard(action), [*range(6), 0.2, *range(6, 12), 0.9]
    )


def test_robotwin_obstacle_contacts_count_only_robot_and_carried_object():
    """Same bodies as the Motion evaluator's obstacle_clear: a drawer or the table touching
    an obstacle is not counted, the carried object is reported apart from robot links."""
    from types import SimpleNamespace as NS

    from platforms.robotwin.policy_io import RoboTwinPolicyIO

    def body(sid, name):
        return NS(entity=NS(per_scene_id=sid, name=name))

    def links(*items):
        return NS(get_links=lambda: [body(s, n) for s, n in items])

    wall, finger, link4, cube, drawer, table = (
        body(1, "wall"), body(2, "fl_link8"), body(3, "fl_link4"),
        body(4, "cube"), body(5, "link_1"), body(6, "table"),
    )  # fmt: skip
    push = [NS(impulse=np.array([0.0, 0.0, 1.0]))]
    contacts = [NS(bodies=[wall, b], points=push) for b in (finger, link4, cube, drawer, table)]
    contacts.append(NS(bodies=[wall, finger], points=[NS(impulse=np.zeros(3))]))  # no force
    env = NS(
        obstacles=[NS(actor=NS(per_scene_id=1))],
        robot=NS(left_entity=links((2, "fl_link8"), (3, "fl_link4")), right_entity=links()),
        subject=NS(actor=NS(per_scene_id=4)),
        evidence=NS(sample=lambda: None),
        scene=NS(get_contacts=lambda: contacts),
    )
    adapter = ToyAdapter()
    adapter.env = env
    io = RoboTwinPolicyIO(adapter)
    assert io.obstacle_contacts() == {}  # installs the per-step hook
    env.evidence.sample()
    env.evidence.sample()
    found = io.obstacle_contacts()
    assert found == {"fl_link8": 2, "fl_link4": 2, "object:cube": 2}
    assert {io.body_part(name) for name in found} == {"gripper", "arm", "object"}
    assert io.body_part("fl_base_link") == "other"


def test_robotwin_policy_io_reports_ee_pose_and_takes_ee_actions():
    from platforms.robotwin.policy_io import RoboTwinPolicyIO

    io = RoboTwinPolicyIO(ToyAdapter())
    io.use_action_type("ee")
    rgb = np.zeros((4, 4, 3), np.uint8)
    native = {
        "observation": {"head_camera": {"rgb": rgb}},
        "joint_action": {
            "left_arm": list(range(6)),
            "left_gripper": 0.2,
            "right_arm": list(range(6, 12)),
            "right_gripper": 0.9,
        },
        "endpose": {
            "left_endpose": [-0.3, -0.3, 0.9, 0.7, 0.0, 0.0, 0.7],
            "right_endpose": [0.3, -0.3, 0.9, 0.7, 0.0, 0.0, 0.7],
        },
    }
    state = build_observation(io, native, step=0, instruction="x")["state"]
    np.testing.assert_array_equal(state["left_ee_pose"], [-0.3, -0.3, 0.9, 0.7, 0.0, 0.0, 0.7])
    action = {k: v for k, v in state.items() if not k.endswith("joint_pos")}
    kind, action = validate_action(action, io.embodiment)
    assert kind == "ee"
    # The 16 values native take_action('ee') takes: per arm pose (xyz + wxyz), then gripper.
    np.testing.assert_array_equal(
        io.action_from_standard(action),
        [-0.3, -0.3, 0.9, 0.7, 0.0, 0.0, 0.7, 0.2, 0.3, -0.3, 0.9, 0.7, 0.0, 0.0, 0.7, 0.9],
    )


def test_robodojo_policy_io_reads_native_state_in_both_control_modes():
    from platforms.robodojo.policy_io import RoboDojoPolicyIO

    adapter = ToyAdapter()
    adapter.control_mode = "joint"
    io = RoboDojoPolicyIO(adapter)
    rgb = np.zeros((4, 4, 3), np.uint8)
    pose = {"left": np.r_[0.1, 0.2, 0.3, 1, 0, 0, 0], "right": np.r_[0.4, 0.5, 0.6, 0, 1, 0, 0]}
    native = {
        "vision": {cam: {"color": rgb} for cam in io.embodiment.cameras.values()},
        "state": {
            "left_arm_joint_state": np.arange(6.0),
            "right_arm_joint_state": np.arange(6.0, 12.0),
            "left_ee_pose": pose["left"],
            "right_ee_pose": pose["right"],
            "left_ee_joint_state": [0.3],
            "right_ee_joint_state": [0.7],
        },
        "instruction": ["native instruction"],
    }
    obs = build_observation(io, native, step=0, instruction=None)
    assert set(obs["images"]) == {"head", "left_wrist", "right_wrist"}
    assert obs["instruction"] == "native instruction"
    joint = {k: v for k, v in obs["state"].items() if not k.endswith("ee_pose")}
    kind, action = validate_action(joint, io.embodiment)
    assert kind == "joint"
    np.testing.assert_array_equal(
        io.action_from_standard(action), np.r_[np.arange(6.0), 0.3, np.arange(6.0, 12.0), 0.7]
    )
    io.use_action_type("ee")
    assert adapter.control_mode == "ee"
    ee = {k: v for k, v in obs["state"].items() if not k.endswith("joint_pos")}
    kind, action = validate_action(ee, io.embodiment)
    assert kind == "ee"
    np.testing.assert_array_equal(
        io.action_from_standard(action), np.r_[pose["left"], 0.3, pose["right"], 0.7]
    )


class Historian(Creep):
    """Keeps its own history: every executed step's observation must arrive exactly once."""

    observe_every_step = True

    def __init__(self, config):
        super().__init__(config)
        self.observed = []

    def observe(self, obs):
        self.observed.append(obs["step"])

    def act(self, obs):
        self.observed.append(obs["step"])
        return super().act(obs)


def test_observe_every_step_delivers_each_observation_once():
    model = Historian({"speed": 0.01})
    outcome = run(ToyAdapter(), model, max_steps=10)
    assert outcome.steps == 10
    # act at 0, 4, 8; observe in between; the observation after step 10 ends the episode.
    assert model.observed == list(range(10))


def test_platform_episode_limit_replaces_max_steps():
    class Limited(ToyIO):
        def episode_over(self):
            return len(self.adapter.steps) >= 6

    adapter = ToyAdapter()
    outcome = run_episode(
        adapter,
        make_entry(),
        3,
        RemoteS1(LocalTransport(Creep({"speed": 0.01}))),
        EvalConfig(max_steps=None),
        io=Limited(adapter),
    )
    assert outcome.steps == 6
    with pytest.raises(ValueError, match="no own episode limit"):
        run(ToyAdapter(), Creep({}), max_steps=None)


def test_declared_action_type_is_enforced():
    class Liar(Creep):
        action_type = "ee"

    with pytest.raises(ValueError):
        run(ToyAdapter(), Liar({}), max_steps=4)


def test_on_step_sees_reset_and_every_step():
    steps = []
    adapter = ToyAdapter()
    run_episode(
        adapter,
        make_entry(),
        3,
        RemoteS1(LocalTransport(Creep({"speed": 0.01}))),
        EvalConfig(max_steps=6),
        io=ToyIO(adapter),
        on_step=lambda obs: steps.append(obs["step"]),
    )
    assert steps == list(range(7))


def test_video_tile_shapes():
    from xsteer.interface.video import tile

    images = {
        "head": np.zeros((480, 640, 3), np.uint8),
        "left_wrist": np.zeros((480, 640, 3), np.uint8),
        "right_wrist": np.zeros((480, 640, 3), np.uint8),
    }
    assert tile(images, 360).shape == (360, 480 + 240, 3)


def test_progress_counts_only_boolean_checks():
    from xsteer.interface.policy_eval import EpisodeOutcome

    structured = {
        "order_valid": False,
        "violations": ["out_of_order:camera@12"],
        "category_complete": {"pen": True},
        "placements": {"camera": "white"},
        "at_origin": True,
        "success": False,
    }
    assert EpisodeOutcome(False, structured, 10).progress == 0.5
    assert EpisodeOutcome(False, {"violations": ["x"]}, 10).progress is None


def evaluate_toy(tmp_path, monkeypatch, *extra, adapter=ToyAdapter, model=None):
    import xsteer.evaluate as evaluate

    suite_path = tmp_path / "suite.json"
    suite = Suite(suite_version="dev", platform="toy", entries=[make_entry()])
    suite_path.write_text(suite.model_dump_json())
    monkeypatch.setattr(evaluate, "_load_adapter", lambda platform: adapter())
    monkeypatch.setattr(evaluate, "load_policy_io", ToyIO)
    if model is not None:
        monkeypatch.setattr("xsteer.serving.load.load_model", lambda *a, **k: model)
    argv = ["--platform", "toy", "--suite", str(suite_path), "--s1-policy", "demo"]
    argv += ["--run-id", "t", "--output", str(tmp_path / "run"), *extra]
    return evaluate.main(argv)


def rows_of(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def test_a_raising_episode_is_recorded_and_retried(tmp_path, monkeypatch, capsys):
    pytest.importorskip("yaml")
    broken = {3}

    class Flaky(ToyAdapter):
        def reset(self, entry, seed):
            if seed in broken:
                raise FileNotFoundError("layout 3 missing")
            return super().reset(entry, seed)

    run_dir = tmp_path / "run"
    args = ("--max-steps", "8")
    assert evaluate_toy(tmp_path, monkeypatch, *args, adapter=Flaky) == 1
    assert [r["seed"] for r in rows_of(run_dir / "results.jsonl")] == [4]
    (error,) = rows_of(run_dir / "errors.jsonl")
    assert (error["seed"], error["error"]) == (3, "FileNotFoundError: layout 3 missing")
    assert "1 episodes raised" in capsys.readouterr().out
    broken.clear()
    assert evaluate_toy(tmp_path, monkeypatch, *args, adapter=Flaky) == 0
    assert [r["seed"] for r in rows_of(run_dir / "results.jsonl")] == [4, 3]


def test_losing_the_model_stops_the_run(tmp_path, monkeypatch):
    pytest.importorskip("yaml")
    from xsteer.interface.policy_eval import TransportError

    class Gone(Creep):
        def act(self, obs):
            raise TransportError("server closed")

    with pytest.raises(TransportError):
        evaluate_toy(tmp_path, monkeypatch, "--max-steps", "8", model=Gone({}))
    assert rows_of(tmp_path / "run/errors.jsonl") == []


def test_status_survives_an_adapter_that_ends_the_process(tmp_path, monkeypatch):
    pytest.importorskip("yaml")
    import xsteer.evaluate as evaluate

    class Ends(ToyAdapter):
        close_ends_process = True

        def reset(self, entry, seed):
            raise ValueError("no scene")

    def leave(status):
        raise SystemExit(status)

    monkeypatch.setattr(evaluate.os, "_exit", leave)
    with pytest.raises(SystemExit) as exit_info:
        evaluate_toy(tmp_path, monkeypatch, "--max-steps", "8", adapter=Ends)
    assert exit_info.value.code == 1


def test_resume_refuses_different_models_or_limits(tmp_path, monkeypatch, capsys):
    pytest.importorskip("yaml")

    def model(checkpoint):
        made = Creep({"speed": 0.01, "checkpoint_path": checkpoint, "api_key": "s3cret"})
        made.policy_name = "creep"
        return made

    run_dir = tmp_path / "run"

    def go(checkpoint, *extra):
        return evaluate_toy(tmp_path, monkeypatch, *extra, model=model(checkpoint))

    assert go("/a", "--max-steps", "8", "--seeds", "1") == 0
    config = (run_dir / "config.json").read_text()
    assert "s3cret" not in config
    (row,) = rows_of(run_dir / "results.jsonl")
    assert row["models"] == {"s1": {"policy": "creep", "checkpoint": "/a"}}
    assert row["cost"]["s1_calls"] == 2 and row["cost"]["s1_act_s"] >= 0

    assert go("/b", "--max-steps", "8") == 2 and "/b" in capsys.readouterr().err
    assert go("/a", "--max-steps", "9") == 2 and "max_steps" in capsys.readouterr().err
    assert len(rows_of(run_dir / "results.jsonl")) == 1
    assert go("/a", "--max-steps", "8") == 0  # more seeds of the same run
    assert [r["seed"] for r in rows_of(run_dir / "results.jsonl")] == [3, 4]
    assert (run_dir / "config.json").read_text() == config
    assert len(rows_of(run_dir / "invocations.jsonl")) == 2


def test_episode_seed_reaches_models_that_take_it():
    class Seeded(Creep):
        def reset(self, seed=None):
            self.seed = seed

    model = Seeded({})
    run(ToyAdapter(), model, max_steps=4)
    assert model.seed == 3
    run(ToyAdapter(), Creep({}), max_steps=4)  # reset(self) keeps working


def test_s2_gets_the_native_instruction():
    class Native(ToyAdapter):
        def _obs(self):
            return {**super()._obs(), "instruction": ["stack the blocks"]}

    planner, adapter, model = Planner({}), Native(), Creep({})
    model.capabilities = S1Capabilities(
        accepts={"text"}, text_levels={TextLevel.TASK, TextLevel.SUBTASK}
    )
    run_episode(
        adapter,
        make_entry(instruction=None, split="standard", factor=None),
        3,
        RemoteS1(LocalTransport(model)),
        EvalConfig(max_steps=4),
        RemoteS2(LocalTransport(planner)),
        ToyIO(adapter),
    )
    assert planner.contexts[0]["instruction"] == "stack the blocks"


def test_lost_connection_is_a_transport_error():
    pytest.importorskip("msgpack")
    pytest.importorskip("websockets")
    from xsteer.interface.policy_eval import TransportError
    from xsteer.serving.client import PolicyClient
    from xsteer.serving.server import PolicyServer

    server = PolicyServer(Creep({}), host="127.0.0.1", port=0)
    server.start_in_thread()
    client = PolicyClient("127.0.0.1", server.port, connect_timeout_s=10)
    try:
        client._ws.close()
        with pytest.raises(TransportError):
            client.call("reset")
    finally:
        server.shutdown()


@pytest.mark.parametrize("mode, pose_dims", [("joint", 6), ("ee", 7)])
def test_robodojo_privileged_gripper_in_both_control_modes(monkeypatch, mode, pose_dims):
    from types import SimpleNamespace

    pytest.importorskip("transforms3d")
    module = pytest.importorskip("platforms.robodojo.adapter")
    adapter = module.RoboDojoAdapter(control_mode=mode)
    adapter._entry = object()
    adapter.env = SimpleNamespace(
        robot_manager=SimpleNamespace(
            get_robot_by_arm_name=lambda name: name,
            get_real_endpose=lambda robot, is_relative: [np.r_[0.1, 0.2, 0.3, 1, 0, 0, 0]],
        ),
        camera_manager=SimpleNamespace(camera_names=[[]]),
        scene_manager=SimpleNamespace(layout_manager=None),
    )
    arms = [np.full(pose_dims, 9.0)] * 2
    adapter.noop_action = lambda: np.r_[arms[0], 0.3, arms[1], 0.7]
    monkeypatch.setattr(module, "native_object_poses", lambda manager: ({}, {}))
    assert adapter.privileged_state().gripper == {"left": 0.3, "right": 0.7}


def test_robodojo_close_after_a_failed_reset(monkeypatch):
    import sys
    from types import ModuleType, SimpleNamespace

    adapter_module = pytest.importorskip("platforms.robodojo.adapter")
    closed = []

    class BaseEnv:
        def close(self):
            closed.append("stage")

    class HalfBuilt(BaseEnv):
        sim = None

        def close(self):
            raise AttributeError("managers not initialized")

    for name in ("env", "env.environment", "env.environment.base_env"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    sys.modules["env.environment.base_env"].BaseEnv = BaseEnv
    adapter = adapter_module.RoboDojoAdapter()
    adapter.env = HalfBuilt()
    adapter._close_env()
    assert closed == ["stage"] and adapter.env is None

    # A running environment that fails to close is dropped too.
    adapter.env = HalfBuilt()
    adapter.env.sim = SimpleNamespace(sim=SimpleNamespace())
    with pytest.raises(AttributeError):
        adapter._close_env()
    assert adapter.env is None and adapter._environment_key is None


def test_success_is_judged_every_step_where_the_platform_asks():
    class Flash(ToyAdapter):
        """Success holds only at step 2, in the middle of a chunk of 4."""

        def check_success(self, entry):
            ok = len(self.steps) == 2
            return {"success": ok, "rubric": {"flash": ok}}

    class EveryStep(ToyIO):
        success_every_step = True

    def go(io_class):
        adapter = Flash()
        config = EvalConfig(max_steps=8)
        s1 = RemoteS1(LocalTransport(Creep({"speed": 0.01})))
        return run_episode(adapter, make_entry(), 3, s1, config, io=io_class(adapter))

    caught, missed = go(EveryStep), go(ToyIO)
    assert (caught.success, caught.steps) == (True, 2)
    assert (missed.success, missed.steps) == (False, 8)


def test_extra_fields_are_optional_and_checked():
    robot = Embodiment(
        arms=[ArmSpec(name="main", arm_dof=2, ee_dof=1)],
        cameras={"front": "native_front"},
        action_types=["joint"],
        extra_action={"base_motion": 2},
        extra_state={"base_pose": 7},
    )
    plain = {"joint_pos": [0, 1], "gripper": [1]}
    assert set(validate_action(plain, robot)[1]) == {"joint_pos", "gripper"}
    kind, action = validate_action({**plain, "base_motion": [0.1, 0]}, robot)
    assert kind == "joint" and action["base_motion"].shape == (2,)
    with pytest.raises(ValueError):
        validate_action({**plain, "base_motion": [0.1]}, robot)
    with pytest.raises(ValueError):
        validate_action({**plain, "base_motion": [0.1, 0]}, ONE_ARM)


def test_libero_policy_io():
    from types import SimpleNamespace

    from platforms.libero.policy_io import LiberoPolicyIO

    robot = SimpleNamespace(controller=SimpleNamespace(output_max=np.r_[[0.05] * 3, [0.5] * 3]))
    adapter = SimpleNamespace(
        name="libero", env=SimpleNamespace(env=SimpleNamespace(robots=[robot]))
    )
    io = LiberoPolicyIO(adapter)
    rgb = np.zeros((4, 4, 3), np.uint8)
    proprio = {
        "robot0_joint_pos": np.zeros(7),
        "robot0_gripper_qpos": np.array([0.02, -0.02]),
        "robot0_eef_pos": np.ones(3),
        "robot0_eef_quat": np.r_[1, 0, 0, 0],
    }
    native = {"image": rgb, "wrist_image": rgb, "proprio": proprio, "instruction": "x"}
    obs = build_observation(io, native, step=0, instruction=None)
    assert obs["state"]["gripper"] == [0.5] and obs["state"]["gripper_qpos"].shape == (2,)
    raw = {"delta_pose": [0.05, -0.1, 0, 0.25, 0, 0], "gripper": [1.0]}
    _, action = validate_action(raw, io.embodiment)
    np.testing.assert_allclose(io.action_from_standard(action), [1, -1, 0, 0.5, 0, 0, -1])


def test_robocasa365_policy_io_drives_arm_and_base():
    from types import SimpleNamespace

    from platforms.robocasa365.policy_io import CAMERAS, RoboCasa365PolicyIO

    arm = SimpleNamespace(output_max=np.r_[[0.05] * 3, [0.5] * 3])
    robot = SimpleNamespace(composite_controller=SimpleNamespace(part_controllers={"right": arm}))
    adapter = SimpleNamespace(name="robocasa365", env=SimpleNamespace(robots=[robot]))
    io = RoboCasa365PolicyIO(adapter)
    native = {f"{name}_image": np.zeros((4, 4, 3), np.uint8) for name in CAMERAS.values()}
    native |= {
        "robot0_joint_pos": np.zeros(7),
        "robot0_gripper_qpos": np.array([0.04, -0.04]),
        "robot0_base_to_eef_pos": np.zeros(3),
        "robot0_base_to_eef_quat": np.r_[1, 0, 0, 0],
        "robot0_base_pos": np.zeros(3),
        "robot0_base_quat": np.r_[1, 0, 0, 0],
    }
    obs = build_observation(io, native, step=0, instruction="x")
    assert obs["state"]["gripper"] == [1.0] and obs["state"]["base_pose"].shape == (7,)
    raw = {"delta_pose": [0.05, 0, 0, 0, 0, 0], "gripper": [0.0]}
    _, action = validate_action(raw, io.embodiment)
    np.testing.assert_allclose(
        io.action_from_standard(action), [1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, -1]
    )
    raw |= {"base_motion": [0.5, 0, 0, 0], "base_mode": [1.0]}
    _, action = validate_action(raw, io.embodiment)
    np.testing.assert_allclose(io.action_from_standard(action)[7:], [0.5, 0, 0, 0, 1])


def test_robocasa_gr1_policy_io_commands_both_arms_and_holds_the_rest():
    from types import SimpleNamespace

    from platforms.robocasa_gr1.policy_io import RoboCasaGR1PolicyIO

    split = {"torso": (0, 3), "right": (3, 10), "left": (10, 17)}
    split |= {"right_gripper": (17, 23), "left_gripper": (23, 29)}
    composite = SimpleNamespace(_action_split_indexes=split)
    adapter = SimpleNamespace(
        name="robocasa_gr1",
        env=SimpleNamespace(robots=[SimpleNamespace(composite_controller=composite)]),
        noop_action=lambda: np.full(29, 9.0),
    )
    io = RoboCasaGR1PolicyIO(adapter)
    native = {"egoview_image": np.zeros((4, 4, 3), np.uint8), "robot0_joint_pos": np.arange(17.0)}
    for arm in ("left", "right"):
        native[f"robot0_{arm}_gripper_qpos"] = np.zeros(11)
        native[f"robot0_base_to_{arm}_eef_pos"] = np.zeros(3)
        native[f"robot0_base_to_{arm}_eef_quat"] = np.r_[1, 0, 0, 0]
    obs = build_observation(io, native, step=0, instruction="x")
    np.testing.assert_array_equal(obs["state"]["waist_joint_pos"], [0, 1, 2])
    np.testing.assert_array_equal(obs["state"]["left_joint_pos"], np.arange(10.0, 17.0))
    raw = {
        "left_joint_pos": [1.0] * 7,
        "right_joint_pos": [2.0] * 7,
        "left_gripper": [5.0] * 6,
        "right_gripper": [-0.5] * 6,
    }
    _, action = validate_action(raw, io.embodiment)
    native_action = io.action_from_standard(action)
    np.testing.assert_array_equal(native_action[0:3], [9, 9, 9])  # waist holds
    np.testing.assert_array_equal(native_action[10:17], [1] * 7)
    np.testing.assert_array_equal(native_action[3:10], [2] * 7)
    np.testing.assert_array_equal(native_action[23:29], [3] * 6)  # clipped
    np.testing.assert_array_equal(native_action[17:23], [-0.5] * 6)
    _, action = validate_action({**raw, "waist_joint_pos": [0.1, 0, 0]}, io.embodiment)
    np.testing.assert_allclose(io.action_from_standard(action)[0:3], [0.1, 0, 0])


def test_robotwin_episode_ends_on_native_success_or_step_limit():
    from types import SimpleNamespace

    from platforms.robotwin.policy_io import RoboTwinPolicyIO

    env = SimpleNamespace(eval_success=False, step_lim=10, take_action_cnt=3)
    io = RoboTwinPolicyIO(SimpleNamespace(name="robotwin", env=env))
    assert not io.episode_over()
    env.eval_success = True
    assert io.episode_over()
    env.eval_success, env.take_action_cnt = False, 10
    assert io.episode_over()
    assert not RoboTwinPolicyIO(SimpleNamespace(name="robotwin", env=None)).episode_over()


def test_policy_sockets_send_no_keepalive_pings():
    # A long simulator reset must not let a ping timeout close the connection.
    pytest.importorskip("websockets")
    pytest.importorskip("msgpack")
    from xsteer.serving import client, server

    assert server.SOCKET["ping_interval"] is None
    assert "ping_interval=None" in Path(client.__file__).read_text()


def test_imitate_demo_reaches_s1_and_s2_unchanged():
    demo = {"uri": "/demos/toy.mp4", "source": "self", "source_seed": 100}
    entry = make_entry(
        track="imitate",
        split="imitate_target",
        instruction="Put the left cup on the coaster.",
        demo=demo,
    )
    adapter, s1, s2 = ToyAdapter(), Creep({"speed": 0.01}), Planner({})
    s1.capabilities = S1Capabilities(accepts={"text"})
    run_episode(
        adapter,
        entry,
        3,
        RemoteS1(LocalTransport(s1)),
        EvalConfig(max_steps=8),
        RemoteS2(LocalTransport(s2)),
        ToyIO(adapter),
    )
    assert s1.seen and all(obs["demo"] == demo for obs in s1.seen)
    context = {"instruction": "Put the left cup on the coaster.", "platform": "toy", "demo": demo}
    assert s2.contexts == [context]


def test_instruct_observations_carry_no_demo():
    s1 = Creep({"speed": 0.01})
    run(ToyAdapter(), s1, max_steps=4)
    assert s1.seen[0]["demo"] is None


def _yaw(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _robocasa365_io(gripper_command=0.0):
    from platforms.robocasa365 import policy_io

    frames = policy_io.Frames(
        base_pos=np.array([1.0, 2.0, 0.0]),
        base_rot=_yaw(np.pi / 2),
        controller_pos=np.array([1.1, 2.0, 0.9]),
        controller_rot=_yaw(np.pi / 2 + 0.3),
        eef_pos=np.array([0.5, 2.6, 1.1]),
        eef_rot=_yaw(0.7) @ np.diag([1.0, -1.0, -1.0]),
        output_max=np.array([0.05, 0.05, 0.05, 0.5, 0.5, 0.5]),
        gripper_command=gripper_command,
        gripper_speed=0.2,
    )

    class Adapter(ToyAdapter):
        def noop_action(self):
            return np.zeros(12)

    class IO(policy_io.RoboCasa365PolicyIO):
        def frames(self):
            return frames

        def delta_scale(self):
            return frames.output_max

    return policy_io, IO(Adapter()), frames


def test_robocasa365_policy_io_observation():
    _, io, _ = _robocasa365_io()
    rgb = np.zeros((4, 4, 3), np.uint8)
    native = {
        "robot0_agentview_left_image": rgb,
        "robot0_eye_in_hand_image": rgb,
        "robot0_joint_pos": np.arange(7.0),
        "robot0_gripper_qpos": np.array([0.01, -0.01]),
        "robot0_base_to_eef_pos": np.array([0.4, 0.1, 0.9]),
        "robot0_base_to_eef_quat": np.array([0.0, 1.0, 0.0, 0.0]),
    }
    obs = build_observation(io, native, step=0, instruction="x")
    assert set(obs["images"]) == {"left", "wrist"}
    np.testing.assert_allclose(obs["state"]["gripper"], [0.25])
    np.testing.assert_allclose(obs["state"]["ee_pose"], [0.4, 0.1, 0.9, 0, 1, 0, 0])
    kind, _ = validate_action(
        {"ee_pose": obs["state"]["ee_pose"], "gripper": obs["state"]["gripper"]}, io.embodiment
    )
    assert kind == "ee"


def test_robocasa365_policy_io_converts_targets_into_controller_deltas():
    policy_io, io, f = _robocasa365_io()
    # Current pose in the base frame, as the observation reports it.
    position = f.base_rot.T @ (f.eef_pos - f.base_pos)
    orientation = f.base_rot.T @ f.eef_rot

    def quat(matrix):
        rotvec = policy_io.mat_to_rotvec(matrix)
        angle = np.linalg.norm(rotvec)
        axis = rotvec / angle if angle else np.zeros(3)
        return np.r_[np.cos(angle / 2), np.sin(angle / 2) * axis]

    turn = policy_io.rotvec_to_mat([0.0, 0.0, 0.1])
    target = np.r_[position + [0.02, 0.0, -0.01], quat(turn @ orientation)]
    native = io.action_from_standard({"ee_pose": target, "gripper": np.array([0.0])})
    assert native.shape == (12,) and not native[7:].any()
    move_world = f.controller_rot @ (native[:3] * 0.05)
    np.testing.assert_allclose(move_world, f.base_rot @ [0.02, 0.0, -0.01], atol=1e-12)
    rotate_world = f.controller_rot @ (native[3:6] * 0.5)
    np.testing.assert_allclose(rotate_world, f.base_rot @ [0.0, 0.0, 0.1], atol=1e-9)
    assert native[6] == 1.0  # close from the neutral finger command

    # delta_ee is the controller's own commanded offset (as in RoboCasa's datasets): no frame
    # change, just the normalization; the gripper is the dataset sign (-1 open, +1 close).
    delta = io.action_from_standard(
        {"delta_pose": np.r_[0.02, 0.0, -0.01, 0.0, 0.0, 0.1], "gripper": np.array([0.0])}
    )
    np.testing.assert_allclose(delta[:6], [0.4, 0.0, -0.2, 0.0, 0.0, 0.2])
    assert delta[6] == 1.0 and delta.shape == (12,)

    far = io.action_from_standard(
        {"ee_pose": np.r_[position + [0.5, 0.0, 0.0], target[3:]], "gripper": np.array([1.0])}
    )
    assert np.abs(far[:3]).max() == pytest.approx(1.0)
    np.testing.assert_allclose(
        f.controller_rot @ far[:3] / np.linalg.norm(far[:3]), f.base_rot @ [1.0, 0, 0], atol=1e-6
    )
    assert far[6] == -1.0


def test_robocasa365_gripper_and_rotation_helpers():
    policy_io, _, f = _robocasa365_io(gripper_command=1.0)
    assert policy_io.gripper_command(f, 0.0) == 0.0
    assert policy_io.gripper_command(f, 1.0) == -1.0
    for rotvec in ([0.3, -0.2, 0.1], [0.0, 0.0, np.pi - 1e-8], [np.pi, 0.0, 0.0]):
        matrix = policy_io.rotvec_to_mat(rotvec)
        np.testing.assert_allclose(
            policy_io.rotvec_to_mat(policy_io.mat_to_rotvec(matrix)), matrix, atol=1e-6
        )


def _marks_cases():
    return [
        {"box": (0.1, 0.2, 0.5, 0.6)},
        {"trace": [[(0.0, 0.9), (0.3, 0.5), (0.45, 0.4)]], "contact": [(0.45, 0.4)]},
        {"point": (0.8, 0.7), "trace": [[(0.2, 0.2), (0.21, 0.2)], [(0.9, 0.9), (0.6, 0.5)]]},
        {
            "box": (0.3, 0.3, 0.4, 0.5),
            "point": (0.7, 0.2),
            "trace": [[(0.0, 1.0), (0.2, 0.6), (0.35, 0.45), (0.36, 0.4)]],
            "contact": [(0.35, 0.4), (0.38, 0.42)],
        },
    ]


def test_example_g1_renderer_matches_the_default_byte_for_byte():
    pytest.importorskip("PIL")
    from pathlib import Path

    from PIL import Image

    from xsteer.primitives.canvas import canvas_jpeg, load_renderer, render_jpegs
    from xsteer.schema import CanvasSlot

    root = Path(__file__).resolve().parents[1]
    example = load_renderer(root / "examples/canvas_renderers/g1.py")
    rng = np.random.default_rng(0)
    image = Image.fromarray(rng.integers(0, 255, (240, 320, 3), dtype=np.uint8))
    for marks in _marks_cases():
        canvas = CanvasSlot(camera="head", **marks)
        ours = render_jpegs(example, image, canvas)
        assert ours == render_jpegs(load_renderer(), image, canvas)
        assert set(ours) == {"canvas", *marks}
        assert ours["canvas"] == canvas_jpeg(image, canvas)  # training's overlay.jpg drawing


def test_custom_canvas_renderer_reaches_s1(tmp_path):
    pytest.importorskip("PIL")
    renderer = tmp_path / "plain.py"
    renderer.write_text(
        "def render(image, marks):\n"
        "    return {'canvas': image, 'turned': image.rotate(90) if marks['box'] else image}\n"
    )
    s1 = Creep({"speed": 0.01})
    s1.capabilities = S1Capabilities(accepts={"text", "canvas"})
    s2 = Planner({"canvas": True})
    run(ToyAdapter(), s1, max_steps=4, s2=s2, canvas_renderer=str(renderer))
    canvas = s1.seen[0]["steer"]["canvas"]
    assert set(canvas["element_jpegs"]) == {"turned"}
    assert canvas["image_jpeg"][:2] == b"\xff\xd8"


def test_goal_images_are_saved_next_to_the_command_log(tmp_path):
    from xsteer.evaluate import command_records
    from xsteer.schema.command import SteerCommand

    commands = [
        SteerCommand(t=0, trigger="start", text={"level": "subtask", "content": "a"}),
        SteerCommand(
            t=16,
            trigger="interval",
            text={"level": "subtask", "content": "b"},
            reference={"goal_image": b"\x89PNG fake", "goal_image_uri": "/s2/goal.png"},
        ),
    ]
    rows = command_records(commands, tmp_path, "E-1__3")
    assert rows[0].get("reference") is None
    assert rows[1]["reference"]["goal_image_file"] == "E-1__3/000016_goal.png"
    assert rows[1]["reference"]["goal_image_uri"] == "/s2/goal.png"
    assert "goal_image" not in rows[1]["reference"]
    assert (tmp_path / "E-1__3/000016_goal.png").read_bytes() == b"\x89PNG fake"


def test_resume_ignores_policy_log_paths(tmp_path):
    """A run resumed on another host/worker differs only in where S2 writes its logs."""
    import json

    from xsteer.evaluate import settings_conflicts

    def settings(log):
        return {
            "platform": "robotwin",
            "models": {
                "s2": {"policy": "p", "config": {"model": "m", "log_path": log, "record_dir": log}}
            },
        }

    (tmp_path / "results.jsonl").write_text('{"seed": 0}\n')
    (tmp_path / "config.json").write_text(json.dumps({"settings": settings("/a/w0.jsonl")}))
    assert settings_conflicts(tmp_path, settings("/b/w7.jsonl")) == []
    retried = settings("/b/w7.jsonl")
    retried["models"]["s2"]["config"]["max_retries"] = 8
    assert settings_conflicts(tmp_path, retried) == []
    changed = settings("/b/w7.jsonl")
    changed["models"]["s2"]["config"]["model"] = "other"
    assert settings_conflicts(tmp_path, changed)
