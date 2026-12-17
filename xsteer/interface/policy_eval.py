"""Unified policy evaluation interface. Spec: docs/specs/interfaces.md §6.

One PolicyIO per platform (platforms/<p>/policy_io.py) and one model per policy
(policies/<name>/model.py) meet here, so N policies and M platforms need N + M adapters
instead of N × M. PolicyIO wraps the platform's PlatformAdapter without changing it.

    adapter.reset/step --PolicyIO--> standard obs --> S1 / S2 (local or policy server)
    adapter.step <--PolicyIO-- standard action <--

Standard observation (plain dict, msgpack friendly):

    format       "xsteer-obs/1"
    platform     platform name
    step         environment steps since reset
    instruction  text S1 should follow: the S2 text command when there is one, else the
                 entry instruction
    images       {camera: H×W×3 uint8 RGB}, standard camera names (Embodiment.cameras)
    state        {"<arm>_joint_pos": (arm_dof,), "<arm>_gripper": (ee_dof,),
                  "<arm>_ee_pose": (7,) optional, xyz + wxyz}
    steer        None, or the latest SteerCommand as a dict (see steer_payload); a canvas
                 carries `image_jpeg`, the frame with the marks drawn, and `element_jpegs`,
                 the renderer's other images ({name: JPEG}; the default g1 renderer: each
                 mark alone). EvalConfig.canvas_renderer picks the renderer (default g1, the
                 drawing of training's overlay.jpg). A reference carries `goal_image`
                 (encoded bytes) when S2 sent one

`<arm>_` is `left_` / `right_`; single-arm robots (arm `main`) drop the prefix. Only sensors
a real policy has may appear: no object poses, depth, segmentation or task metadata.

Standard action: one dict per control step; a model returns a chunk (list of dicts).

    joint     <arm>_joint_pos (arm_dof,) absolute targets + <arm>_gripper (ee_dof,)
    ee        <arm>_ee_pose (7,) absolute end-effector target + <arm>_gripper. The pose is the
              platform's own end-effector pose (Embodiment.ee_frame says which link and
              frame), i.e. what its observation reports and its IK takes, so a policy
              trained on that platform's data sends what it was trained on.
    delta_ee  <arm>_delta_pose (6,) dxyz + axis-angle in the base frame + <arm>_gripper

Every arm must be commanded in each action, with one action type per action. Gripper values
for a 1-DoF gripper are openings in [0, 1], 1 = fully open.

A platform may declare more sensor and command fields (Embodiment.extra_state and
extra_action), e.g. a mobile base. Extra action fields are optional: a policy that does not
send them leaves that part of the robot still.
"""

from __future__ import annotations

import importlib
import inspect
import json
import re
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from inspect import isclass
from typing import Any, Literal, Protocol

import numpy as np
from pydantic import BaseModel

from xsteer.platform import PlatformAdapter
from xsteer.schema.command import Arm, S1Capabilities, SteerCommand, TextLevel
from xsteer.schema.result import Cost, EpisodeResult
from xsteer.schema.suite import SuiteEntry

OBS_FORMAT = "xsteer-obs/1"
ACTION_FIELDS = {
    "joint": ("joint_pos", "gripper"),
    "ee": ("ee_pose", "gripper"),
    "delta_ee": ("delta_pose", "gripper"),
}
STATE_FIELDS = ("joint_pos", "gripper", "ee_pose")
# What a policy that declares nothing is assumed to read: the task instruction as text.
DEFAULT_S1_CAPABILITIES = S1Capabilities(accepts={"text"}, text_levels={TextLevel.TASK})

Action = dict[str, np.ndarray]
ActionType = Literal["joint", "ee", "delta_ee"]


# ------------------------------------------------------------------- platform side


class ArmSpec(BaseModel):
    name: Arm
    arm_dof: int  # values in `<arm>_joint_pos`
    ee_dof: int  # values in `<arm>_gripper`; 1 = opening in [0, 1], 1 = fully open


class Embodiment(BaseModel):
    """What a platform exposes to policies.

    `cameras` maps the standard camera name (`head`, `left_wrist`, ...) to the native one,
    so a canvas drawn on a native camera finds its standard image. A single arm is named
    `main`, and its keys carry no prefix.
    """

    arms: list[ArmSpec]
    cameras: dict[str, str]
    action_types: list[ActionType]
    control_hz: float | None = None
    ee_frame: str | None = None  # what `<arm>_ee_pose` means on this platform
    extra_state: dict[str, int] = {}  # further proprioceptive fields and their sizes
    extra_action: dict[str, int] = {}  # further optional command fields and their sizes

    def prefix(self, arm: str) -> str:
        return "" if arm == "main" else f"{arm}_"

    def standard_camera(self, name: str) -> str:
        if name in self.cameras:
            return name
        for standard, native in self.cameras.items():
            if native == name:
                return standard
        raise KeyError(f"unknown camera {name!r}")


class PolicyIO(ABC):
    """Platform side of the interface: platforms/<p>/policy_io.py defines one subclass.

    It converts what the adapter's reset/step return and what its step takes; the adapter
    itself stays untouched, since validation evidence pins adapter sources.
    """

    embodiment: Embodiment
    # True on platforms that do not end the episode on success themselves: the loop then
    # judges after every step, so the chunk length does not change what counts as success.
    success_every_step: bool = False

    def __init__(self, adapter: PlatformAdapter):
        self.adapter = adapter

    @abstractmethod
    def standard_observation(self, obs: dict[str, Any]) -> dict[str, Any]:
        """Return {"images": {standard camera: H×W×3 uint8}, "state": {standard key: array}}."""

    @abstractmethod
    def action_from_standard(self, action: Action) -> np.ndarray:
        """Convert one validated standard action into the array adapter.step() takes."""

    def use_action_type(self, action_type: str) -> None:
        """Switch the adapter to the control mode of `action_type` (before reset).

        Platforms whose adapter has a control-mode flag override this.
        """
        if action_type not in self.embodiment.action_types:
            raise ValueError(
                f"{self.adapter.name} takes {self.embodiment.action_types}, not {action_type!r}"
            )

    def episode_over(self) -> bool:
        """True once the platform ends the episode itself (its own step limit or success)."""
        return False


def load_policy_io(adapter: PlatformAdapter) -> PolicyIO:
    try:
        module = importlib.import_module(f"platforms.{adapter.name}.policy_io")
    except ModuleNotFoundError as exc:
        package = f"platforms.{adapter.name}"
        if exc.name not in (package, f"{package}.policy_io"):
            raise
        raise NotImplementedError(f"{adapter.name}: no policy_io.py yet") from None
    classes = [
        cls
        for cls in vars(module).values()
        if isclass(cls) and issubclass(cls, PolicyIO) and cls.__module__ == module.__name__
    ]
    if len(classes) != 1:
        raise ValueError(f"{module.__name__} must define one PolicyIO subclass")
    return classes[0](adapter)


# ---------------------------------------------------------------------------- format


def _field_dims(embodiment: Embodiment, field_name: str) -> dict[str, int]:
    dims = {}
    for arm in embodiment.arms:
        key = embodiment.prefix(arm.name) + field_name
        dims[key] = {"joint_pos": arm.arm_dof, "gripper": arm.ee_dof, "ee_pose": 7}.get(
            field_name, 6
        )
    return dims


def action_dims(embodiment: Embodiment, action_type: str) -> dict[str, int]:
    """Key -> dimension of a complete action of `action_type`."""
    if action_type not in ACTION_FIELDS:
        raise ValueError(f"unknown action type {action_type!r}")
    dims: dict[str, int] = {}
    for name in ACTION_FIELDS[action_type]:
        dims.update(_field_dims(embodiment, name))
    return dims


def validate_action(action: dict[str, Any], embodiment: Embodiment) -> tuple[str, Action]:
    """Return (action type, action as float64 arrays). Raises ValueError on any mismatch."""
    if not isinstance(action, dict) or not action:
        raise ValueError(f"an action must be a non-empty dict, got {type(action).__name__}")
    keys = set(action) - set(embodiment.extra_action)
    matches = [
        kind for kind in embodiment.action_types if keys == set(action_dims(embodiment, kind))
    ]
    if len(matches) != 1:
        expected = {kind: sorted(action_dims(embodiment, kind)) for kind in embodiment.action_types}
        raise ValueError(f"action keys {sorted(action)} match none of {expected}")
    kind = matches[0]
    result = {}
    dims = action_dims(embodiment, kind)
    dims.update({key: dim for key, dim in embodiment.extra_action.items() if key in action})
    for key, dim in dims.items():
        value = np.asarray(action[key], dtype=np.float64)
        if value.shape != (dim,):
            raise ValueError(f"action[{key!r}] has shape {value.shape}, expected ({dim},)")
        if not np.isfinite(value).all():
            raise ValueError(f"action[{key!r}] is not finite")
        if key.endswith("gripper") and dim == 1 and not 0.0 <= value[0] <= 1.0:
            raise ValueError(f"action[{key!r}] must be an opening in [0, 1]")
        result[key] = value
    return kind, result


def normalize_chunk(chunk: Any) -> list[dict[str, Any]]:
    """Accept one action dict or a non-empty list of them."""
    if isinstance(chunk, dict):
        chunk = [chunk]
    if not isinstance(chunk, (list, tuple)) or not chunk:
        raise ValueError("a policy must return an action dict or a non-empty list of them")
    return list(chunk)


def steer_payload(
    command: SteerCommand | None,
    canvas_jpeg: bytes | None = None,
    canvas_elements: dict[str, bytes] | None = None,
) -> dict | None:
    if command is None:
        return None
    payload = command.model_dump(mode="json")
    if payload.get("canvas") is not None:
        if canvas_jpeg is None:
            raise ValueError("a canvas command needs its rendered JPEG")
        payload["canvas"]["image_jpeg"] = canvas_jpeg
        if canvas_elements is not None:
            payload["canvas"]["element_jpegs"] = canvas_elements
    if command.reference is not None and command.reference.goal_image is not None:
        payload["reference"]["goal_image"] = command.reference.goal_image
    return payload


def task_instruction(instruction: str | None, native_obs: dict[str, Any]) -> str | None:
    """The entry's instruction, or the simulator's own one for native tasks (None)."""
    if instruction is not None:
        return instruction
    native = native_obs.get("instruction")
    if isinstance(native, (list, tuple)):
        native = native[0] if native else None
    return None if native is None else str(native)


def build_observation(
    io: PolicyIO,
    native_obs: dict[str, Any],
    *,
    step: int,
    instruction: str | None,
    command: SteerCommand | None = None,
    canvas_jpeg: bytes | None = None,
    demo: dict[str, Any] | None = None,
    canvas_elements: dict[str, bytes] | None = None,
) -> dict[str, Any]:
    """Turn an adapter observation into a checked standard observation.

    `demo` is the Imitate entry's demonstration (``DemoRef`` as JSON: uri, source, source_seed),
    passed unchanged on every observation; None outside Imitate.
    """
    embodiment, name = io.embodiment, io.adapter.name
    standard = io.standard_observation(native_obs)
    if set(standard) != {"images", "state"}:
        raise ValueError(f"{name}: standard_observation must return images and state")
    images = {}
    for camera, image in standard["images"].items():
        if camera not in embodiment.cameras:
            raise ValueError(f"{name}: undeclared camera {camera!r}")
        image = np.asarray(image)
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"{name}: camera {camera!r} is not H×W×3 uint8")
        images[camera] = image
    allowed = {}
    for state_field in STATE_FIELDS:
        allowed.update(_field_dims(embodiment, state_field))
    allowed.update(embodiment.extra_state)
    state = {}
    for key, value in standard["state"].items():
        if key not in allowed:
            raise ValueError(f"{name}: non-standard state key {key!r}")
        value = np.asarray(value, dtype=np.float64)
        if value.shape != (allowed[key],):
            raise ValueError(f"{name}: state[{key!r}] has shape {value.shape}")
        state[key] = value
    instruction = task_instruction(instruction, native_obs)
    if command is not None and command.text is not None:
        instruction = command.text.content
    return {
        "format": OBS_FORMAT,
        "platform": name,
        "step": step,
        "instruction": instruction,
        "images": images,
        "state": state,
        "steer": steer_payload(command, canvas_jpeg, canvas_elements),
        "demo": demo,
    }


def render_canvas(
    io: PolicyIO,
    obs: dict[str, Any],
    command: SteerCommand,
    renderer: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, bytes]:
    """The images S1 sees for a canvas command, {name: JPEG}: the command's camera at issue
    time drawn by `renderer` (default g1, like overlay.jpg); "canvas" is the main image."""
    from PIL import Image  # annotation extra

    from xsteer.primitives.canvas import load_renderer, render_jpegs

    camera = io.embodiment.standard_camera(command.canvas.camera)
    image = Image.fromarray(obs["images"][camera])
    return render_jpegs(renderer or load_renderer(), image, command.canvas)


# ------------------------------------------------------------------- model templates


SECRET_KEY = re.compile(r"(api_?key|secret|password|(^|_)token$)", re.IGNORECASE)


def model_identity(model: Any) -> dict[str, Any]:
    """What a model reports for the record: policy name, checkpoint and its configuration.

    load_model() sets `policy_name`. Keys that look like credentials are left out.
    """
    config = {
        key: value
        for key, value in (getattr(model, "config", None) or {}).items()
        if key != "policy_dir" and not SECRET_KEY.search(key)
    }
    checkpoint = config.get("checkpoint_path") or config.get("checkpoint")
    return {
        "policy": getattr(model, "policy_name", None),
        "checkpoint": None if checkpoint is None else str(checkpoint),
        "config": json.loads(json.dumps(config, default=str)),
    }


def takes_seed(model: Any) -> bool:
    return "seed" in inspect.signature(model.reset).parameters


class PolicyModel(ABC):
    """S1 template. Copy policies/demo/model.py and fill these in.

    The server builds the model once as Model(config) with the dict from deploy.yml and
    keeps it across episodes; reset() clears per-episode state.
    """

    # Slots this S1 reads; the loop refuses to send others. Override for steerable models.
    capabilities: S1Capabilities = DEFAULT_S1_CAPABILITIES
    # The one action type this model returns; the platform switches its control mode to it.
    action_type: ActionType = "joint"
    # True for models that keep their own observation history (e.g. VPP2): the loop then
    # also sends every observation inside a chunk through observe(). act(obs) always
    # receives the observation it acts on, so each observation reaches the model once.
    observe_every_step: bool = False

    def __init__(self, config: dict[str, Any]):
        self.config = config

    def reset(self, seed: int | None = None) -> None:  # noqa: B027 (optional hook)
        """Clear per-episode state (history buffers, cached commands, RNG streams).

        `seed` is the episode seed: a model that samples should reseed from it, so a resumed
        run gives the same actions. A model that does not sample may define reset(self).
        """

    @abstractmethod
    def act(self, obs: dict[str, Any]) -> list[dict[str, Any]]:
        """Return an action chunk (one standard action dict per control step) for obs."""

    def observe(self, obs: dict[str, Any]) -> None:  # noqa: B027 (optional hook)
        """Record an observation inside a chunk (only called if observe_every_step)."""

    def describe(self) -> dict[str, Any]:
        return {
            "role": "s1",
            "capabilities": self.capabilities.model_dump(mode="json"),
            "action_type": self.action_type,
            "observe_every_step": self.observe_every_step,
            "reset_seed": takes_seed(self),
            "identity": model_identity(self),
        }


class PlannerModel(ABC):
    """S2 template: turns the task context and observations into SteerCommands."""

    def __init__(self, config: dict[str, Any]):
        self.config = config

    @abstractmethod
    def reset(self, task_context: dict[str, Any]) -> None:
        """task_context: {"instruction": ...} (Instruct), a demo (Imitate), past attempts."""

    @abstractmethod
    def plan(self, obs: dict[str, Any], history: list[dict[str, Any]]) -> dict[str, Any]:
        """Return a SteerCommand as a dict (validated by the loop) for obs."""

    def describe(self) -> dict[str, Any]:
        return {"role": "s2", "identity": model_identity(self)}


# ----------------------------------------------------------------------- transports


class TransportError(RuntimeError):
    """The connection to the model is gone; unlike a failed call, no later call can work."""


class Transport(Protocol):
    """Anything with call(method, payload). Local (in-process) or PolicyClient (websocket)."""

    def call(self, method: str, payload: Any = None) -> Any: ...

    def close(self) -> None: ...


SERVED_METHODS = frozenset({"describe", "reset", "act", "observe", "plan"})


class LocalTransport:
    """Run a model in-process with exactly the dispatch rules of the policy server."""

    def __init__(self, model: PolicyModel | PlannerModel):
        self.model = model

    def call(self, method: str, payload: Any = None) -> Any:
        return dispatch(self.model, method, payload)

    def close(self) -> None:
        pass


def dispatch(model: Any, method: str, payload: Any) -> Any:
    """Shared by LocalTransport and the server, so local and remote runs behave alike."""
    if method not in SERVED_METHODS:
        raise ValueError(f"method {method!r} is not served")
    if method == "describe":
        return model.describe()
    if method == "reset":
        return model.reset(**(payload or {}))
    if method == "act":
        return model.act(payload)
    if method == "observe":
        return model.observe(payload)
    return model.plan(payload["obs"], payload["history"])


class RemoteS1:
    """The evaluation loop's view of an S1, whatever the transport."""

    def __init__(self, transport: Transport):
        self.transport = transport
        info = transport.call("describe") or {}
        caps = info.get("capabilities")
        self.capabilities = S1Capabilities.model_validate(caps) if caps else DEFAULT_S1_CAPABILITIES
        self.action_type = info.get("action_type", "joint")
        self.observe_every_step = bool(info.get("observe_every_step", False))
        self.reset_seed = bool(info.get("reset_seed", False))
        self.identity: dict[str, Any] = info.get("identity") or {}
        self.calls = 0
        self.act_s = self.observe_s = 0.0

    def reset(self, seed: int | None = None) -> None:
        self.transport.call("reset", {"seed": seed} if self.reset_seed else None)

    def act(self, obs: dict[str, Any]) -> list[dict[str, Any]]:
        self.calls += 1
        started = time.monotonic()
        chunk = self.transport.call("act", obs)
        self.act_s += time.monotonic() - started
        return normalize_chunk(chunk)

    def observe(self, obs: dict[str, Any]) -> None:
        started = time.monotonic()
        self.transport.call("observe", obs)
        self.observe_s += time.monotonic() - started


class RemoteS2:
    def __init__(self, transport: Transport):
        self.transport = transport
        self.identity: dict[str, Any] = (transport.call("describe") or {}).get("identity") or {}
        self.calls = 0
        self.plan_s = 0.0

    def reset(self, task_context: dict[str, Any]) -> None:
        self.transport.call("reset", {"task_context": task_context})

    def plan(self, obs: dict[str, Any], history: list[SteerCommand]) -> SteerCommand:
        self.calls += 1
        started = time.monotonic()
        raw = self.transport.call(
            "plan", {"obs": obs, "history": [cmd.model_dump(mode="json") for cmd in history]}
        )
        self.plan_s += time.monotonic() - started
        return SteerCommand.model_validate(raw)


# ---------------------------------------------------------------------- episode loop


@dataclass
class EvalConfig:
    # Environment control steps per episode, same for every system. None: the platform's
    # own limit ends the episode (PolicyIO.episode_over), as in its native evaluation.
    max_steps: int | None
    s2_interval: int | None = None  # re-plan after this many steps (trigger "interval")
    # Stop early on success, judged after every chunk, or after every step where the
    # platform asks for it (PolicyIO.success_every_step).
    stop_on_success: bool = True
    # How canvases are drawn for S1: a renderer file (xsteer.primitives.canvas.load_renderer),
    # None for the default g1 drawing.
    canvas_renderer: str | None = None


# Rubric booleans that are verdicts on the whole episode, not task checks (EpisodeOutcome.progress).
VERDICTS = ("success", "success_without_finish", "overall_success", "ever_success")


@dataclass
class EpisodeOutcome:
    success: bool
    rubric: dict[str, Any]  # as the platform returned it (JSON-safe)
    steps: int
    commands: list[SteerCommand] = field(default_factory=list)
    s1_calls: int = 0
    s2_calls: int = 0
    wall_s: float = 0.0
    # Platform terminal-check details (e2e harness), e.g. terminal_validation_ticks.
    evaluation: dict[str, Any] = field(default_factory=dict)
    s1_act_s: float = 0.0
    s1_observe_s: float = 0.0
    s2_plan_s: float = 0.0

    @property
    def progress(self) -> float | None:
        """Share of the rubric's true/false checks that hold, the success verdicts excluded.

        Some tasks return a structured result (violation lists, per-object placements);
        only its boolean entries count, and a rubric without any gives None.
        """
        checks = [v for k, v in self.rubric.items() if isinstance(v, bool) and k not in VERDICTS]
        return sum(checks) / len(checks) if checks else None


def run_episode(
    adapter: PlatformAdapter,
    entry: SuiteEntry,
    seed: int,
    s1: RemoteS1,
    config: EvalConfig,
    s2: RemoteS2 | None = None,
    io: PolicyIO | None = None,
    on_step: Callable[[dict[str, Any]], None] | None = None,
) -> EpisodeOutcome:
    """Run one (entry, seed) for an S1, optionally steered by an S2.

    S2 is queried at the start and then every `s2_interval` steps, always between chunks:
    a chunk is executed to its end (or to the step budget) before S2 sees the scene again.
    `on_step` receives the standard observation after reset and after every step (videos).
    """
    io = io or load_policy_io(adapter)
    if config.max_steps is None and type(io).episode_over is PolicyIO.episode_over:
        raise ValueError(f"{adapter.name} has no own episode limit; set max_steps")
    io.use_action_type(s1.action_type)
    renderer = None
    if s2 is not None:
        from xsteer.primitives.canvas import load_renderer

        renderer = load_renderer(config.canvas_renderer)
    started = time.monotonic()
    native = adapter.reset(entry, seed)
    s1.reset(seed)
    demo = entry.demo.model_dump(mode="json") if entry.demo is not None else None
    if s2 is not None:
        instruction = task_instruction(entry.instruction, native)
        context = {"instruction": instruction, "platform": adapter.name}
        if demo is not None:
            context["demo"] = demo
        s2.reset(context)
    command: SteerCommand | None = None
    canvas: bytes | None = None
    canvas_elements: dict[str, bytes] | None = None
    commands: list[SteerCommand] = []
    step = last_plan = 0
    s1_calls, s2_calls = s1.calls, s2.calls if s2 else 0
    act_s, observe_s, plan_s = s1.act_s, s1.observe_s, s2.plan_s if s2 else 0.0

    def current() -> dict[str, Any]:
        return build_observation(
            io,
            native,
            step=step,
            instruction=entry.instruction,
            command=command,
            canvas_jpeg=canvas,
            demo=demo,
            canvas_elements=canvas_elements,
        )

    def running() -> bool:
        return (config.max_steps is None or step < config.max_steps) and not io.episode_over()

    if on_step is not None:
        on_step(current())
    result: dict[str, Any] = {"success": False, "rubric": {}}
    while running():
        obs = current()
        if s2 is not None and (
            not commands or (config.s2_interval and step - last_plan >= config.s2_interval)
        ):
            planned = s2.plan(obs, commands)
            if planned.t != step:
                raise ValueError(f"S2 command has t={planned.t}, expected {step}")
            s1.capabilities.check(planned)
            command, last_plan = planned, step
            canvas = canvas_elements = None
            if command.canvas:
                canvas_elements = render_canvas(io, obs, command, renderer)
                canvas = canvas_elements.pop("canvas")
            commands.append(command)
            obs = current()
        chunk = s1.act(obs)
        for index, raw in enumerate(chunk):
            if not running():
                break
            kind, action = validate_action(raw, io.embodiment)
            if kind != s1.action_type:
                raise ValueError(f"S1 declared {s1.action_type!r} actions but sent {kind!r}")
            native = adapter.step(io.action_from_standard(action))
            step += 1
            if on_step is not None:
                on_step(current())
            if config.stop_on_success and io.success_every_step:
                result = adapter.check_success(entry)
                if result["success"]:
                    break
            # The observation after the chunk's last action goes to the next act() instead.
            if s1.observe_every_step and index < len(chunk) - 1 and running():
                s1.observe(current())
        if config.stop_on_success:
            if not io.success_every_step:
                result = adapter.check_success(entry)
            if result["success"]:
                break
    if not config.stop_on_success or not result["success"]:
        result = adapter.check_success(entry)
    return EpisodeOutcome(
        success=bool(result["success"]),
        rubric=_json_safe(result.get("rubric", {})),
        steps=step,
        commands=commands,
        s1_calls=s1.calls - s1_calls,
        s2_calls=(s2.calls - s2_calls) if s2 else 0,
        wall_s=time.monotonic() - started,
        s1_act_s=s1.act_s - act_s,
        s1_observe_s=s1.observe_s - observe_s,
        s2_plan_s=(s2.plan_s - plan_s) if s2 else 0.0,
    )


def _json_safe(value: Any) -> Any:
    """numpy scalars/arrays and tuples to plain JSON values, recursively."""
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def to_result(
    outcome: EpisodeOutcome,
    *,
    run_id: str,
    suite_version: str,
    entry: SuiteEntry,
    seed: int,
    system: dict[str, str],
    git_commit: str,
    command_log_uri: str | None = None,
    models: dict[str, dict[str, str]] | None = None,
) -> EpisodeResult:
    return EpisodeResult(
        run_id=run_id,
        suite_version=suite_version,
        entry_id=entry.entry_id,
        seed=seed,
        system=system,
        models=models or {},
        success=outcome.success,
        progress=outcome.progress,
        command_log_uri=command_log_uri,
        cost=Cost(
            calls=outcome.s1_calls + outcome.s2_calls,
            wall_s=outcome.wall_s,
            s1_calls=outcome.s1_calls,
            s1_act_s=outcome.s1_act_s,
            s1_observe_s=outcome.s1_observe_s,
            s2_calls=outcome.s2_calls,
            s2_plan_s=outcome.s2_plan_s,
        ),
        git_commit=git_commit,
    )
