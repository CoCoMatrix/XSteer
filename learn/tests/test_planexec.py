"""Offline checks of the planexec S1 / S2 wrappers (policies/planexec_s*).

They need bench's policy evaluation interface (xsteer.interface.policy_eval), newer than the
xsteer revision pinned in pyproject.toml; with the pinned one they are skipped.
"""

import base64
import io
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("yaml")
pytest.importorskip("xsteer.interface.policy_eval")
from xsteer.interface.policy_eval import (  # noqa: E402
    ArmSpec,
    Embodiment,
    EvalConfig,
    LocalTransport,
    PolicyIO,
    RemoteS1,
    RemoteS2,
    run_episode,
)
from xsteer.platform import Capabilities, PlatformAdapter, PrivilegedState  # noqa: E402
from xsteer.schema.suite import SuiteEntry  # noqa: E402
from xsteer.serving.load import load_model, parse_overrides  # noqa: E402

POLICIES = Path(__file__).resolve().parents[1] / "policies"


def load(name, *overrides):
    return load_model(POLICIES / name, parse_overrides(list(overrides)))


# ------------------------------------------------- a one-arm toy platform (as in bench tests)


class ToyAdapter(PlatformAdapter):
    """A 2-joint arm with one 8x8 camera that succeeds once joint 0 exceeds 1.0."""

    name = "toy"
    capabilities = Capabilities(
        object_gt="none", has_expert=False, arms=["main"], cameras=["front"]
    )

    def __init__(self):
        self.q, self.gripper, self.steps = np.zeros(2), 1.0, []

    def reset(self, entry, seed):
        self.q, self.steps = np.zeros(2), []
        return self._obs()

    def _obs(self):
        return {"cam": np.full((8, 8, 3), 100, np.uint8), "q": self.q.copy(), "g": self.gripper}

    def step(self, action):
        action = np.asarray(action)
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
        return {"success": reached, "rubric": {"reached": reached}}


class ToyIO(PolicyIO):
    embodiment = Embodiment(
        arms=[ArmSpec(name="main", arm_dof=2, ee_dof=1)],
        cameras={"front": "native_front"},
        action_types=["joint"],
    )

    def standard_observation(self, obs):
        return {
            "images": {"front": obs["cam"]},
            "state": {"joint_pos": obs["q"], "gripper": np.array([obs["g"]])},
        }

    def action_from_standard(self, action):
        return np.r_[action["joint_pos"], action["gripper"]]


ENTRY = SuiteEntry(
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


def run(adapter, s1, max_steps, s2=None, **config):
    return run_episode(
        adapter,
        ENTRY,
        3,
        RemoteS1(LocalTransport(s1)),
        EvalConfig(max_steps=max_steps, **config),
        RemoteS2(LocalTransport(s2)) if s2 else None,
        ToyIO(adapter),
    )


class Recorder:
    """Wraps an executor and keeps every ExecutorInput it receives."""

    def __init__(self, executor):
        self.executor, self.inputs = executor, []

    def reset(self, seed=None):
        self.executor.reset(seed)

    def act(self, inp):
        self.inputs.append(inp)
        return self.executor.act(inp)


def test_hold_executor_without_s2_holds_still_on_the_task_instruction():
    s1 = load("planexec_s1", "chunk_size=3")
    s1.executor = Recorder(s1.executor)
    adapter = ToyAdapter()
    outcome = run(adapter, s1, max_steps=6)
    assert outcome.steps == 6 and outcome.s1_calls == 2
    np.testing.assert_array_equal(adapter.steps[-1], [0, 0, 1])
    assert {inp.text for inp in s1.executor.inputs} == {"reach the left target"}
    assert all(inp.canvas_jpeg is None for inp in s1.executor.inputs)


def test_canvas_only_command_keeps_the_previous_subtask_text():
    pytest.importorskip("PIL")
    s1 = load("planexec_s1", "chunk_size=2")
    s1.executor = Recorder(s1.executor)
    s2 = load("planexec_s2", "planner=scripted", "scripted_mode=alternate", "canvas_camera=front")
    outcome = run(ToyAdapter(), s1, max_steps=6, s2=s2, s2_interval=2)
    assert [c.slots() for c in outcome.commands] == [{"text"}, {"canvas"}, {"text"}]
    inputs = s1.executor.inputs
    assert [inp.text for inp in inputs] == [
        "scripted subtask 1",
        "scripted subtask 1",  # canvas-only: obs["instruction"] fell back to the task
        "scripted subtask 3",
    ]
    assert inputs[0].canvas_jpeg is None
    assert inputs[1].canvas_jpeg[:2] == b"\xff\xd8"
    assert inputs[2].canvas_jpeg is None  # a new text subtask clears the old marks
    assert [inp.command_t for inp in inputs] == [0, 2, 4]


def test_unknown_backends_are_rejected():
    with pytest.raises(ValueError, match="unknown executor"):
        load("planexec_s1", "executor=nope")
    with pytest.raises(ValueError, match="unknown planner"):
        load("planexec_s2", "planner=nope")


import json  # noqa: E402
import sys  # noqa: E402
from types import SimpleNamespace  # noqa: E402


class FakeChat:
    """Stands in for client.chat.completions; replies with queued texts (or raises them)."""

    def __init__(self, replies):
        self.replies, self.requests = list(replies), []

    def create(self, **kwargs):
        self.requests.append(kwargs)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, dict):
            reply = json.dumps(reply)
        usage = SimpleNamespace(prompt_tokens=100, completion_tokens=20)
        message = SimpleNamespace(content=reply)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)


class FakeImages:
    def __init__(self, fail=False):
        self.fail, self.requests = fail, []

    def edit(self, **kwargs):
        import base64
        import io

        from PIL import Image

        self.requests.append(kwargs)
        if self.fail:
            raise RuntimeError("502 upstream")
        buffer = io.BytesIO()
        Image.new("RGB", (64, 32), (10, 200, 10)).save(buffer, "PNG")
        data = SimpleNamespace(b64_json=base64.b64encode(buffer.getvalue()).decode(), url=None)
        return SimpleNamespace(data=[data])


def openai_s2(monkeypatch, replies, *overrides, image_fail=False):
    monkeypatch.setenv("TEST_PLANNER_KEY", "sk-test")
    s2 = load(
        "planexec_s2",
        "planner=openai",
        "api_key_env=TEST_PLANNER_KEY",
        "coord_camera=front",
        "cameras=[front]",
        *overrides,
    )
    chat, images = FakeChat(replies), FakeImages(image_fail)
    s2.planner._client = SimpleNamespace(chat=SimpleNamespace(completions=chat), images=images)
    return s2, chat, images


def s2_modules():
    return sys.modules["planexec_s2_elements"], sys.modules["planexec_s2_prompting"]


# The toy camera is 8x8 pixels, so pixel 7 is the far edge (unit 1.0, lcoord 255).
PICK = {
    "status": "done",
    "subtask": "pick up the cup with the left arm",
    "stage": "pick",
    "object": "cup",
    "arm": "left",
    "box": [1, 2, 5, 6],
    "contact": [3, 4],
    "traces": [{"arm": "left", "points": [[0, 7], [3, 4]]}],
}
PLACE = {
    "status": "done",
    "subtask": "place the cup on the coaster",
    "stage": "place",
    "object": "cup",
    "destination": "coaster",
    "arm": "left",
    "box": [1, 2, 5, 6],
    "point": [7, 7],
    "traces": [{"arm": "left", "points": [[3, 4], [7, 7]]}],
}


def run_s2(s2, steps=4, interval=2):
    s1 = load("planexec_s1", "chunk_size=2")
    s1.executor = Recorder(s1.executor)
    outcome = run(ToyAdapter(), s1, max_steps=steps, s2=s2, s2_interval=interval)
    return outcome, s1.executor.inputs


def test_text_only_planner_sends_natural_subtasks_and_counts_usage(monkeypatch):
    pytest.importorskip("PIL")
    replies = [PICK, "Sure:\n```json\n" + json.dumps(PLACE) + "\n```"]
    s2, chat, _ = openai_s2(
        monkeypatch, replies, "price_input_per_mtok=1", "price_output_per_mtok=10"
    )
    outcome, inputs = run_s2(s2)
    assert [c.text.content for c in outcome.commands] == [PICK["subtask"], PLACE["subtask"]]
    assert {c.text.form for c in outcome.commands} == {"natural"}
    assert [inp.text_form for inp in inputs] == ["natural", "natural"]
    first, second = chat.requests
    assert first["model"] == "gpt-6.2-astra"
    prompt = second["messages"][1]["content"]
    assert "Task: reach the left target" in prompt[0]["text"]
    assert "1. pick up the cup" in prompt[0]["text"]
    assert prompt[2]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    usage = s2.describe()["usage"]
    assert usage["calls"] == 2 and usage["input_tokens"] == 200 and usage["output_tokens"] == 40
    assert usage["usd"] == pytest.approx((200 * 1 + 40 * 10) / 1e6)


def test_lcoord_text_carries_box_point_trace_and_contact(monkeypatch):
    pytest.importorskip("PIL")
    elements = "elements=[box,contact,point,trace]"
    s2, chat, _ = openai_s2(monkeypatch, [PICK, PLACE], elements)
    outcome, _ = run_s2(s2)
    pick, place = (c.text for c in outcome.commands)
    assert pick.form == place.form == "lcoord"
    # pixel x/7*255: 1 -> 36, 2 -> 73, 3 -> 109, 4 -> 146, 5 -> 182, 6 -> 219, 7 -> 255
    assert pick.content == (
        "pick up the cup at [36, 73, 182, 219] and grasp the cup at [109, 146]"
        " and move along [0, 255], [109, 146]"
    )
    assert place.content == (
        "put the cup at [36, 73, 182, 219] on the coaster at [255, 255] "
        "and move along [109, 146], [255, 255]"
    )
    system = chat.requests[0]["messages"][0]["content"]
    assert '"contact"' in system and "8x8 image" in system
    assert s2.planner.current.contact is None  # PLACE carries no contact
    assert s2.planner.issued == [PICK["subtask"], PLACE["subtask"]]


def test_platform_picks_the_camera_and_how_the_prompt_names_it(monkeypatch):
    pytest.importorskip("PIL")
    monkeypatch.setenv("TEST_PLANNER_KEY", "sk-test")
    s2 = load(
        "planexec_s2",
        "planner=openai",
        "api_key_env=TEST_PLANNER_KEY",
        "platform=libero",
        "elements=[box]",
    )
    assert s2.planner.coord_camera == "front" and s2.planner.cameras == ["front"]
    chat = FakeChat([PICK, PLACE])
    s2.planner._client = SimpleNamespace(chat=SimpleNamespace(completions=chat), images=None)
    run_s2(s2)
    assert "(the front camera)" in chat.requests[0]["messages"][0]["content"]
    # robotwin is the default; an explicit camera still wins over the platform's
    assert load("planexec_s2", "planner=scripted").planner.camera == "head"
    scripted = load("planexec_s2", "planner=scripted", "platform=libero", "canvas_camera=x")
    assert scripted.planner.camera == "x"
    with pytest.raises(ValueError, match="unknown platform"):
        load("planexec_s2", "planner=scripted", "platform=nowhere")


def test_single_arm_platform_never_mentions_arms(monkeypatch):
    pytest.importorskip("PIL")
    monkeypatch.setenv("TEST_PLANNER_KEY", "sk-test")
    s2 = load(
        "planexec_s2",
        "planner=openai",
        "api_key_env=TEST_PLANNER_KEY",
        "platform=libero",
        "elements=[box,contact,trace]",
    )
    # A single-arm reply names no arm; the contact and the one trace are the robot's arm.
    pick = {k: v for k, v in PICK.items() if k != "arm"}
    pick.update(subtask="pick up the cup", traces=[{"points": [[0, 7], [3, 4]]}])
    chat = FakeChat([pick, dict(pick, status="in_progress")])
    s2.planner._client = SimpleNamespace(chat=SimpleNamespace(completions=chat), images=None)
    outcome, _ = run_s2(s2)
    system = chat.requests[0]["messages"][0]["content"]
    assert "single-arm robot" in system and "bimanual" not in system
    assert '"arm"' not in system and ' arm"' not in system and "left arm" not in system
    el = s2.planner.current
    assert el.arm == "main" and [tr.arm for tr in el.traces] == ["main"]
    assert outcome.commands[0].text.content == (
        "pick up the cup at [36, 73, 182, 219] and grasp the cup at [109, 146]"
        " and move along [0, 255], [109, 146]"
    )
    # robotwin keeps the bimanual prompt and the arm field
    _, prompting = s2_modules()
    bimanual = prompting.system_prompt(["trace"], False, "pixels")
    assert "bimanual" in bimanual and '"arm"' in bimanual


def test_robodojo_prompt_keeps_the_arm_field_out_of_the_sentence(monkeypatch):
    pytest.importorskip("PIL")
    monkeypatch.setenv("TEST_PLANNER_KEY", "sk-test")
    s2 = load(
        "planexec_s2",
        "planner=openai",
        "api_key_env=TEST_PLANNER_KEY",
        "platform=robodojo",
        "coord_camera=front",
        "cameras=[front]",
        "elements=[box,contact,trace]",
    )
    chat = FakeChat([PICK, PLACE])
    s2.planner._client = SimpleNamespace(chat=SimpleNamespace(completions=chat), images=None)
    run_s2(s2)
    system = chat.requests[0]["messages"][0]["content"]
    assert "bimanual" in system and '"arm": "left", "right" or "both"' in system
    assert "grasp the white cube block" in system and "Do not name the arm" in system
    assert "with the left arm" not in system
    assert s2.planner.current.traces[0].arm == "left"  # traces still carry the arm


def test_continuing_subtask_keeps_its_elements_and_frame(monkeypatch):
    pytest.importorskip("PIL")
    keep = dict(PICK, status="in_progress", box=[0, 0, 7, 7])
    s2, _, _ = openai_s2(monkeypatch, [PICK, keep], "elements=[box]")
    outcome, _ = run_s2(s2)
    first, second = (c.text.content for c in outcome.commands)
    assert first == second == "pick up the cup at [36, 73, 182, 219]"
    assert s2.planner.current.t == 0 and s2.planner.issued == [PICK["subtask"]]


def test_failed_status_replans_the_same_subtask_after_retry_min_steps(monkeypatch):
    pytest.importorskip("PIL")
    failed = dict(PICK, status="failed", box=[0, 0, 7, 7])
    s2, _, _ = openai_s2(monkeypatch, [PICK, failed, failed], "elements=[box]", "retry_min_steps=4")
    outcome, _ = run_s2(s2, steps=6)
    texts = [c.text.content for c in outcome.commands]
    assert texts[0] == texts[1] == "pick up the cup at [36, 73, 182, 219]"  # step 2 < 4
    assert texts[2] == "pick up the cup at [0, 0, 255, 255]"  # step 4: re-planned
    assert s2.planner.current.t == 4 and s2.planner.issued == [PICK["subtask"]] * 2


def test_auto_selection_sends_only_what_the_model_chose(monkeypatch):
    pytest.importorskip("PIL")
    pick = dict(PICK, use=["trace", "contact", "nonsense"])
    s2, chat, _ = openai_s2(monkeypatch, [pick], "elements=[box,contact,trace]", "selection=auto")
    outcome, _ = run_s2(s2, steps=2)
    assert outcome.commands[0].text.content == (
        "grasp the cup at [109, 146] and move along [0, 255], [109, 146]"
    )
    assert s2.planner.current.use == ["contact", "trace"]  # config order; nonsense ignored
    assert '"use"' in chat.requests[0]["messages"][0]["content"]


def test_goal_image_is_written_and_sent_as_reference(monkeypatch, tmp_path):
    pytest.importorskip("PIL")
    from PIL import Image

    s2, _, images = openai_s2(monkeypatch, [PICK], "elements=[goal_image]", f"goal_dir={tmp_path}")
    outcome, inputs = run_s2(s2, steps=2)
    uri = outcome.commands[0].reference.goal_image_uri
    assert inputs[0].goal_image_uri == uri and uri.startswith(str(tmp_path))
    assert inputs[0].goal_image == Path(uri).read_bytes()  # the bytes travel with the command
    assert Image.open(uri).size == (8, 8)  # resized to the camera frame
    assert images.requests[0]["model"] == "gpt-image-2"
    assert PICK["subtask"] in images.requests[0]["prompt"]
    assert s2.describe()["usage"]["images"] == 1


def test_failed_goal_image_is_skipped(monkeypatch, tmp_path):
    pytest.importorskip("PIL")
    log = tmp_path / "s2.jsonl"
    s2, _, _ = openai_s2(
        monkeypatch,
        [PICK],
        "elements=[goal_image]",
        f"goal_dir={tmp_path}",
        f"log_path={log}",
        image_fail=True,
    )
    outcome, _ = run_s2(s2, steps=2)
    assert outcome.commands[0].reference is None
    record = json.loads(log.read_text().splitlines()[0])
    assert "502 upstream" in record["goal_image_error"]


class _FakeMiniMax:
    """A local MiniMax-style /v1/images/edits server: replays `codes`, then answers 200 with
    the uploaded image (so the edit is the identity)."""

    def __init__(self, codes=()):
        import http.server
        import threading

        fake = self
        self.codes, self.bodies, self.headers = list(codes), [], []

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.bodies.append(body)
                fake.headers.append(dict(self.headers))
                code = fake.codes.pop(0) if fake.codes else 200
                if code == 200:
                    image = body["images"][0]["image_url"].split(",", 1)[1]
                    reply = {
                        "data": [{"b64_json": image, "seed": 7}],
                        "base_resp": {"status_code": 0},
                    }
                else:
                    reply = {"base_resp": {"status_code": code, "status_msg": f"busy {code}"}}
                raw = json.dumps(reply).encode()
                self.send_response(code)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *args):
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


def test_goal_image_from_a_minimax_endpoint(monkeypatch, tmp_path):
    pytest.importorskip("PIL")
    from PIL import Image

    fake = _FakeMiniMax(codes=[503])
    monkeypatch.setenv("TEST_H3_URL", fake.url)
    monkeypatch.setenv("TEST_H3_TOKEN", "h3-secret")
    log = tmp_path / "s2.jsonl"
    s2, _, images = openai_s2(
        monkeypatch,
        [PICK],
        "elements=[goal_image]",
        f"goal_dir={tmp_path}",
        f"log_path={log}",
        "goal_backend=minimax",
        "goal_base_url_env=TEST_H3_URL",
        "goal_api_key_env=TEST_H3_TOKEN",
        "goal_seed=7",  # goal_fit defaults to pad for minimax
    )
    monkeypatch.setattr(sys.modules["planexec_s2_goal_image"].time, "sleep", lambda s: None)
    outcome, inputs = run_s2(s2, steps=2)
    uri = outcome.commands[0].reference.goal_image_uri
    assert inputs[0].goal_image == Path(uri).read_bytes()
    assert Image.open(uri).size == (8, 8)
    assert images.requests == []  # the planner endpoint drew nothing
    assert len(fake.bodies) == 2  # 503 retried
    body = fake.bodies[-1]
    assert body["model"] == "MiniMax-H3-Image" and body["seed"] == 7 and body["size"] == "1344x768"
    assert PICK["subtask"] in body["prompt"]
    assert fake.headers[-1]["Authorization"] == "Bearer h3-secret"
    sent = Image.open(io.BytesIO(base64.b64decode(body["images"][0]["image_url"].split(",", 1)[1])))
    assert sent.size == (14, 8)  # padded to 1344:768
    record = json.loads(log.read_text().splitlines()[0])
    assert record["goal_image_meta"]["seed"] == 7


def test_minimax_goal_image_needs_its_address_and_token(monkeypatch, tmp_path):
    monkeypatch.setenv("TEST_PLANNER_KEY", "sk-test")
    monkeypatch.delenv("NO_SUCH_H3_TOKEN", raising=False)
    with pytest.raises(ValueError, match="NO_SUCH_H3_TOKEN"):
        load(
            "planexec_s2",
            "planner=openai",
            "api_key_env=TEST_PLANNER_KEY",
            "elements=[goal_image]",
            f"goal_dir={tmp_path}",
            "goal_backend=minimax",
            "goal_base_url=http://127.0.0.1:1",
            "goal_api_key_env=NO_SUCH_H3_TOKEN",
        )


def test_pad_fit_keeps_pixel_coordinates():
    pytest.importorskip("PIL")
    from PIL import Image

    load("planexec_s2", "planner=scripted")  # registers the sibling modules
    goal_image = sys.modules["planexec_s2_goal_image"]
    frame = np.zeros((48, 64, 3), np.uint8)
    frame[10:20, 30:40] = 255
    seen = {}

    def identity(png, prompt):
        seen["size"] = Image.open(io.BytesIO(png)).size
        big = Image.open(io.BytesIO(png)).resize((1344, 768))  # the model's fixed output size
        out = io.BytesIO()
        big.save(out, "PNG")
        return out.getvalue()

    import tempfile

    path = Path(tempfile.mkdtemp()) / "g.png"
    goal_image.generate_goal_image(identity, frame, "x", path, fit="pad", aspect=1344 / 768)
    assert seen["size"] == (84, 48)
    result = np.asarray(Image.open(path))
    assert result.shape == frame.shape
    assert np.abs(result.astype(int) - frame).mean() < 8  # same place, no stretch


def test_bad_json_is_reasked_then_falls_back_to_the_last_command(monkeypatch, tmp_path):
    pytest.importorskip("PIL")
    log = tmp_path / "s2.jsonl"
    replies = ["not json", PICK, "still not json", "nope", RuntimeError("down")]
    s2, chat, _ = openai_s2(monkeypatch, replies, f"log_path={log}")
    outcome, _ = run_s2(s2, steps=6)
    assert [c.text.content for c in outcome.commands] == [PICK["subtask"]] * 3
    assert len(chat.requests) == 5
    records = [json.loads(line) for line in log.read_text().splitlines()]
    assert "error" not in records[0] and len(records[0]["replies"]) == 2
    assert "unusable reply" in records[1]["error"] and records[1]["fallback"]
    assert "down" in records[2]["error"]
    assert s2.describe()["usage"]["failed_calls"] == 2


def test_first_failure_falls_back_to_the_task_text(monkeypatch):
    pytest.importorskip("PIL")
    s2, _, _ = openai_s2(monkeypatch, [RuntimeError("down")])
    outcome, _ = run_s2(s2, steps=2)
    assert outcome.commands[0].text.level == "task"
    assert outcome.commands[0].text.content == "reach the left target"


def test_call_budget_repeats_the_last_command(monkeypatch):
    pytest.importorskip("PIL")
    s2, chat, _ = openai_s2(monkeypatch, [PICK], "max_calls_per_episode=1")
    outcome, _ = run_s2(s2, steps=6)
    assert len(outcome.commands) == 3 and len(chat.requests) == 1


def test_planner_config_is_checked(monkeypatch, tmp_path):
    monkeypatch.delenv("TEST_PLANNER_KEY", raising=False)
    with pytest.raises(ValueError, match="TEST_PLANNER_KEY"):
        load("planexec_s2", "planner=openai", "api_key_env=TEST_PLANNER_KEY")
    monkeypatch.setenv("TEST_PLANNER_KEY", "sk-test")
    base = ("planner=openai", "api_key_env=TEST_PLANNER_KEY")
    with pytest.raises(ValueError, match="coord_output"):
        load("planexec_s2", *base, "coord_output=overlay")
    with pytest.raises(ValueError, match="goal_dir"):
        load("planexec_s2", *base, "elements=[goal_image]")
    with pytest.raises(ValueError, match="unknown elements"):
        load("planexec_s2", *base, "elements=[mask]")


def test_canvas_mode_sends_the_marks_and_records_each_drawing(monkeypatch, tmp_path):
    pytest.importorskip("PIL")
    keep = dict(PICK, status="in_progress")
    s2, _, _ = openai_s2(
        monkeypatch,
        [PICK, keep],
        "elements=[box,contact,point,trace]",
        "coord_output=canvas",
        f"record_dir={tmp_path}",
    )
    outcome, inputs = run_s2(s2)
    first_cmd, second_cmd = outcome.commands
    assert first_cmd.text.content == PICK["subtask"] and first_cmd.text.form == "natural"
    assert first_cmd.canvas.camera == "front"
    assert first_cmd.canvas.box == pytest.approx((1 / 7, 2 / 7, 5 / 7, 6 / 7))
    assert first_cmd.canvas.point is None  # a pick has no target point
    assert first_cmd.canvas.trace == [[(0.0, 1.0), (3 / 7, 4 / 7)]]
    assert first_cmd.canvas.contact == [(3 / 7, 4 / 7)]
    assert second_cmd.canvas == first_cmd.canvas
    assert inputs[0].canvas_jpeg[:2] == b"\xff\xd8"
    assert set(inputs[0].canvas_elements) == {"box", "trace", "contact"}

    (episode,) = [p for p in tmp_path.iterdir() if p.is_dir()]
    first, second = episode / "00000", episode / "00002"
    for call in (first, second):
        result = json.loads((call / "result.json").read_text())
        assert result["request"]["system"] and result["replies"] and result["command"]
        assert (call / "input_front.jpg").stat().st_size > 0
    names = {p.name for p in first.iterdir()}
    assert {"canvas_box.jpg", "canvas_trace.jpg", "canvas_contact.jpg", "canvas_sent.jpg"} <= names
    assert "canvas_point.jpg" not in names
    assert json.loads((first / "result.json").read_text())["elements"]["contact"]
    assert json.loads((second / "result.json").read_text())["current_subtask_t"] == 0
    assert not (second / "canvas_box.jpg").exists()  # same subtask, drawn once


def test_s1_keeps_the_first_drawing_of_an_unchanged_canvas():
    s1 = load("planexec_s1")
    marks = {"camera": "head", "box": [0.1, 0.1, 0.2, 0.2], "point": None, "trace": None}

    def steer(t, jpeg, **changes):
        canvas = dict(marks, image_jpeg=jpeg, **changes)
        return {"steer": {"t": t, "text": None, "canvas": canvas}, "instruction": "x"}

    s1._update_steer(steer(0, b"first"))
    s1._update_steer(steer(10, b"redrawn on a later frame"))
    assert s1.canvas_jpeg == b"first"
    s1._update_steer(steer(20, b"new marks", box=[0.3, 0.3, 0.4, 0.4]))
    assert s1.canvas_jpeg == b"new marks"


def test_elements_are_validated_and_converted():
    E, P = s2_modules()
    reply = {
        "subtask": "x",
        "stage": "grasp",
        "box": [5, 6, 1, 2],
        "point": "here",
        "traces": [
            {"arm": "left", "points": [[i, i] for i in range(12)]},
            {"arm": "middle", "points": [[0, 0], [1, 1]]},
            {"arm": "right", "points": [[0, 0]]},
        ],
    }
    el = E.parse_elements(
        reply, t=3, space="norm1000", size=(8, 8), wanted={"box", "point", "trace"}
    )
    assert el.stage == "other" and el.box == (0.001, 0.002, 0.005, 0.006)
    assert el.point is None and len(el.traces) == 1 and len(el.traces[0].points) == 9
    assert el.traces[0].points[0] == (0.0, 0.0) and el.traces[0].points[-1] == (0.011, 0.011)
    assert len(el.issues) == 5
    assert P.parse_json('ok {"subtask": "a"} done') == {"subtask": "a"}
    with pytest.raises(ValueError):
        P.parse_json("no json")


def test_both_halves_report_identity_and_s1_takes_the_seed(monkeypatch):
    s1 = load("planexec_s1")
    info = s1.describe()
    assert info["reset_seed"] is True
    assert info["identity"]["policy"] == "planexec_s1"
    s2, _, _ = openai_s2(monkeypatch, [], "model=some-vlm")
    identity = s2.describe()["identity"]
    assert identity["policy"] == "planexec_s2" and identity["checkpoint"] == "some-vlm"
    assert "api_key_env" not in identity["config"]  # key-like fields stay out of the results
    outcome = run(ToyAdapter(), s1, max_steps=2)
    assert outcome.steps == 2


LIBERO_PLAN = {
    "subtasks": [
        {
            "stage": "pick",
            "subtask": "Pick up the cream cheese.",
            "object": "cream cheese",
            "destination": None,
        },
        {
            "stage": "place",
            "subtask": "place the cream cheese in the basket",
            "object": "cream cheese",
            "destination": "basket",
        },
    ]
}


def fixed_s2(monkeypatch, replies, *overrides):
    pytest.importorskip("PIL")
    monkeypatch.setenv("TEST_PLANNER_KEY", "sk-test")
    s2 = load(
        "planexec_s2",
        "planner=openai",
        "api_key_env=TEST_PLANNER_KEY",
        "platform=libero",
        "plan_mode=fixed_list",
        "elements=[box]",
        "coord_camera=front",
        "cameras=[front]",
        *overrides,
    )
    chat = FakeChat(replies)
    s2.planner._client = SimpleNamespace(chat=SimpleNamespace(completions=chat), images=None)
    return s2, chat


def test_fixed_list_plans_once_and_sends_the_list_sentences(monkeypatch):
    track = {"status": "in_progress", "subtask_index": 1, "box": [1, 2, 5, 6]}
    s2, chat = fixed_s2(
        monkeypatch,
        [
            LIBERO_PLAN,
            dict(track, status="done"),  # first call: no current subtask -> item 1 anyway
            track,  # item 1 in progress
            dict(track, status="done", subtask_index=2),
            dict(track, status="in_progress", subtask_index=2),
        ],
        "coord_output=none",
    )
    outcome, _ = run_s2(s2, steps=8)
    # the plan call: its own prompt, the task text only
    plan_system = chat.requests[0]["messages"][0]["content"]
    assert "split the task into the list of subtasks" in plan_system
    # the tracking call shows the plan and asks for an index, not a sentence
    track_system = chat.requests[1]["messages"][0]["content"]
    assert '"subtask_index"' in track_system and '"subtask":' not in track_system
    user = chat.requests[3]["messages"][1]["content"][0]["text"]
    assert "1. pick up the cream cheese  <- current" in user
    texts = [c.text.content for c in outcome.commands if c.text]
    # lowercased, period dropped: the list's sentences, never a reply's own wording
    assert texts[0] == "pick up the cream cheese"
    assert texts[-1] == "place the cream cheese in the basket"
    assert s2.planner.plan_list[1]["destination"] == "basket"


def test_fixed_list_keeps_the_index_within_stay_next_or_back_to_a_pick(monkeypatch):
    s2, chat = fixed_s2(monkeypatch, [LIBERO_PLAN])
    planner = s2.planner
    planner.reset({"instruction": "pick up the cream cheese and place it in the basket"})
    frame = np.zeros((8, 8, 3), np.uint8)
    obs = {"step": 0, "images": {"front": frame}, "instruction": "x"}
    chat.replies += [
        {"status": "in_progress", "subtask_index": 2},  # first: always item 1
        {"status": "done", "subtask_index": 7},  # out of range: done -> next item
        {"status": "failed", "subtask_index": 1},  # back to the pick: allowed
        {"status": "in_progress", "subtask_index": 2, "task_done": False},  # one on: allowed
        {"status": "done", "subtask_index": 2},  # last item done -> task done
    ]
    seen = []
    for step in range(5):
        planner.plan(dict(obs, step=step * 10), [])
        seen.append(planner.index)
    assert seen == [0, 1, 0, 1, 1]
    assert planner.task_done


def test_fixed_list_needs_a_plan_prompt_for_the_platform(monkeypatch):
    monkeypatch.setenv("TEST_PLANNER_KEY", "sk-test")
    load("planexec_s2", "planner=scripted")  # registers the sibling modules
    # every platform has one now: take GR1's away to check the error
    monkeypatch.delitem(sys.modules["planexec_s2_prompting"].PLAN_PROMPTS, "robocasa_gr1")
    with pytest.raises(ValueError, match="no plan prompt"):
        load(
            "planexec_s2",
            "planner=openai",
            "api_key_env=TEST_PLANNER_KEY",
            "platform=robocasa_gr1",
            "plan_mode=fixed_list",
        )


ROBOTWIN_PLAN = {
    "subtasks": [
        {
            "stage": "pick",
            "arm": "right",
            "subtask": "Pick up the brown top sauce can with the right arm.",
            "object": "sauce can",
            "destination": None,
        },
        {
            "stage": "place",
            "arm": "right",
            "subtask": "Place the brown top sauce can next to the kitchenpot with the right arm.",
            "object": "sauce can",
            "destination": "next to the kitchenpot",
        },
    ]
}


def test_fixed_list_on_robotwin_keeps_the_period_and_takes_the_arm_from_the_plan(monkeypatch):
    s2, chat = fixed_s2(
        monkeypatch,
        [ROBOTWIN_PLAN],
        "platform=robotwin",
        "coord_camera=head",
        "cameras=[head]",
        "elements=[contact]",
    )
    planner = s2.planner
    planner.reset(
        {"instruction": "Pick the brown top sauce can and position it next to the kitchenpot"}
    )
    obs = {"step": 0, "images": {"head": np.zeros((8, 8, 3), np.uint8)}, "instruction": "x"}
    chat.replies += [
        {"status": "done", "subtask_index": 1, "contact": [3, 3], "arm": "left"},
        {"status": "done", "subtask_index": 2, "contact": [4, 4]},
    ]
    planner.plan(obs, [])
    assert planner.current.subtask == "Pick up the brown top sauce can with the right arm."
    assert planner.current.arm == "right"  # the plan's arm, not the reply's
    planner.plan(dict(obs, step=10), [])
    assert (
        planner.current.destination == "next to the kitchenpot" and planner.current.arm == "right"
    )
