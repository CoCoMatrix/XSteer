"""Minimal, identical harness for frontier models that control the robot end-to-end.

The model runs either in our own API loop or inside a general CLI agent (Claude Code, Codex;
xsteer/agents/cli_harness.py) that sees only the benchmark's MCP tools. Rules
(docs/specs/interfaces.md §7):
- observation = exactly the policy observation; no depth, segmentation, object poses or
  camera parameters;
- action = absolute TCP target poses (base frame) + gripper + duration, executed by the
  platform's own IK / OSC controller; collision-aware motion planning is not allowed;
- simulation is paused during model calls; the action budget equals the policy budget;
- forbidden: privileged state, per-task notes or demos, cross-trial memory, per-task prompts;
- report calls, tokens, USD and latency for every episode.

`RobotSession` owns one (entry, seed) episode. The agent drives it with text commands
(`status`, `observe`, `move_eef ...`, `finish`) through whatever tool layer runs the model
(an MCP server for a CLI agent, or a reference driver). Every command that touches the robot
writes the new camera images and state into the agent's workspace. `move_eef` sends the same
absolute `ee` target through the platform's PolicyIO every control step until the arm is
within tolerance and has stopped, or the move times out, so a model is not penalized by a
controller that only covers part of each commanded step. Success is judged by the platform's
predicate when the episode ends and is not shown to the agent.

On platforms whose PolicyIO implements the optional mobility hooks (`mobility_limits`,
`mobility_state`, `with_mobility`; RoboCasa365's PandaOmron) the session also offers `torso`
(absolute lift height) and `move_base` (relative forward / left / turn), both closed-loop on the
measured base pose and torso height, with the arm held still in the base frame; between
commands the base pose and torso height are held. These are not part of the standard action;
`E2EConfig.mobility=False` turns them off.
"""

from __future__ import annotations

import dataclasses
import json
import shlex
import time
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from xsteer.interface.policy_eval import (
    EpisodeOutcome,
    PolicyIO,
    _json_safe,
    build_observation,
    load_policy_io,
    validate_action,
)
from xsteer.platform import PlatformAdapter
from xsteer.schema.suite import SuiteEntry

DEFAULT_MAX_CALLS = 80
HARD_MAX_CALLS = 400
MIN_AUTO_CALLS = 40
MAX_AUTO_CALLS = 200  # before command_scale
STEPS_PER_AUTO_CALL = 10  # auto command budget: one command per 10 native control steps
MAX_WAYPOINTS_PER_CALL = 8
MAX_STEP_DISPLACEMENT_M = 0.10

FREE_COMMANDS = ("help", "status")
# How the model reads and writes the gripper orientation (orientation.py):
#   axes  approach and closing direction vectors (default; chosen from the layer-1 quiz)
#   rpy   roll/pitch/yaw in degrees
#   quat  unit quaternion wxyz
ORIENTATION_ARGS = {
    "axes": ("approach", "closing"),
    "rpy": ("roll", "pitch", "yaw"),
    "quat": ("qw", "qx", "qy", "qz"),
}
ORIENTATIONS = tuple(ORIENTATION_ARGS)
COMMON_MOVE_ARGS = ("arm", "x", "y", "z", "gripper", "duration")
BASE_ARGS = ("forward", "left", "turn", "duration")
TORSO_ARGS = ("height", "duration")
MOBILITY_HOOKS = ("mobility_limits", "mobility_state", "with_mobility")
AXIS_WORDS = {
    "down": (0, 0, -1), "up": (0, 0, 1),
    "+x": (1, 0, 0), "-x": (-1, 0, 0), "+y": (0, 1, 0), "-y": (0, -1, 0),
    "+z": (0, 0, 1), "-z": (0, 0, -1),
}  # fmt: skip
MIN_AXES_ANGLE_DEG = 60.0  # approach and closing closer than this are rejected, not straightened
# The gripper's approach (wrist -> fingertips) and closing (finger travel) axes in the ee frame;
# PolicyIO.gripper_axes overrides this default.
DEFAULT_GRIPPER_AXES = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
HALF_TURN = np.diag([1.0, -1.0, -1.0])  # about the approach axis, in gripper axes


def _motion_profile(cruise: float, accel: float):
    """(progress(t) in [0, 1], total time) for a move taking `cruise` s at full speed.

    accel 0: constant speed. Otherwise a trapezoid that takes `accel` s to reach full speed
    and to stop (a triangle when the move is too short to reach it).
    """
    if cruise <= 0:
        return (lambda t: 1.0), 0.0
    if accel <= 0:
        return (lambda t: min(1.0, t / cruise)), cruise
    rate = 1.0 / (cruise * accel)  # normalised acceleration
    if cruise >= accel:
        total = cruise + accel
        speed = 1.0 / cruise

        def progress(t: float) -> float:
            if t < accel:
                return 0.5 * rate * t * t
            if t < total - accel:
                return 0.5 * rate * accel * accel + speed * (t - accel)
            return 1.0 - 0.5 * rate * max(0.0, total - t) ** 2

    else:
        total = 2.0 * np.sqrt(cruise * accel)

        def progress(t: float) -> float:
            if t < total / 2:
                return 0.5 * rate * t * t
            return 1.0 - 0.5 * rate * max(0.0, total - t) ** 2

    return progress, total


@dataclass
class E2EConfig:
    # Control steps per episode, the same budget a policy gets. None: the platform's own
    # episode limit (PolicyIO.episode_over) ends the episode.
    max_steps: int | None
    max_commands: int | None = DEFAULT_MAX_CALLS  # robot commands; status and help are free
    # Task-scaled budgets, for platforms whose PolicyIO reports a native step limit
    # (native_step_limit / set_step_limit). motion_scale: control steps = scale x native limit.
    # max_commands=None: one command per STEPS_PER_AUTO_CALL native steps, in
    # [MIN_AUTO_CALLS, MAX_AUTO_CALLS] (DEFAULT_MAX_CALLS without a native limit), then times
    # command_scale (at most HARD_MAX_CALLS).
    motion_scale: float | None = None
    command_scale: float = 1.0
    max_step_displacement: float = MAX_STEP_DISPLACEMENT_M
    move_timeout_s: float = 4.0  # default and upper bound of `duration`
    # Platforms without steps_reach_target: None sends the final target every step, so the
    # platform's own controller jumps there (RoboDojo: within one 40 ms control step). A
    # speed limit walks the target there along a straight line / slerp at most this fast,
    # then waits for the arm to settle as before.
    max_ee_speed: float | None = None  # m/s
    max_ee_turn_deg_s: float = 90.0  # deg/s, used with max_ee_speed
    # With max_ee_speed: seconds to reach that speed (and to stop from it); 0 starts and stops
    # at full speed within one control step.
    ee_accel_s: float = 0.0
    # Platforms with PolicyIO.set_ik_guard (RoboDojo): largest joint change (rad) per control
    # step; a move whose next IK solution jumps further stops and says why. None: off.
    ik_guard_rad: float | None = None
    # A target this much beyond max_step_displacement is still accepted (models aim at exactly
    # the limit and miss it by rounding).
    step_slack_m: float = 0.0
    # Add the platform's PolicyIO.finish_rule (what success requires of the robot itself at
    # the end, e.g. arms back at their start poses) to the task text.
    finish_rules: bool = False
    position_tolerance: float = 0.005  # m
    rotation_tolerance_deg: float = 3.0
    settle_speed: float = 0.002  # m per control step below which the arm counts as stopped
    gripper_timeout_s: float = 1.5
    reach_gripper_steps: int = 6  # steps_reach_target platforms: most steps for the gripper
    # Platforms whose one step already moves to the target (PolicyIO.steps_reach_target):
    # steps per move_eef, the first plus corrections from where the arm ended up.
    reach_attempts: int = 3
    image_quality: int = 90
    orientation: str = "axes"  # one of ORIENTATIONS
    # Mobile base and torso (only where the PolicyIO has the mobility hooks).
    mobility: bool = True
    max_base_move_m: float = 1.0  # per move_base command
    max_base_turn_deg: float = 90.0
    base_timeout_s: float = 8.0  # default and upper bound of move_base `duration`
    base_position_tolerance: float = 0.01  # m
    base_rotation_tolerance_deg: float = 1.0
    base_slowdown_m: float = 0.10  # full speed beyond this error, proportional below
    base_slowdown_deg: float = 10.0
    base_min_command: float = 0.3  # normalized; weaker commands lose to the wheels' friction
    # Stop when the base got less than 1 cm and 1 degree closer to the target in this long
    # (blocked if still far), e.g. pressed or sliding along furniture.
    base_stall_s: float = 1.0
    torso_timeout_s: float = 4.0
    torso_tolerance: float = 0.003  # m

    max_information_calls: int | None = None

    def __post_init__(self) -> None:
        if self.orientation not in ORIENTATIONS:
            raise ValueError(f"orientation must be one of {ORIENTATIONS}")
        if self.max_commands is not None and not 1 <= self.max_commands <= HARD_MAX_CALLS:
            raise ValueError(f"max_commands must be in [1, {HARD_MAX_CALLS}]")
        if self.motion_scale is not None and self.motion_scale <= 0:
            raise ValueError("motion_scale must be positive")
        if self.command_scale <= 0:
            raise ValueError("command_scale must be positive")
        if self.ee_accel_s < 0 or self.step_slack_m < 0:
            raise ValueError("ee_accel_s and step_slack_m must be nonnegative")
        if self.ik_guard_rad is not None and self.ik_guard_rad <= 0:
            raise ValueError("ik_guard_rad must be positive")


@dataclass
class SessionRecord:
    commands: list[dict[str, Any]] = field(default_factory=list)
    finish_reason: str | None = None


class RobotSession:
    """One episode of end-to-end control through absolute end-effector targets."""

    def __init__(
        self,
        adapter: PlatformAdapter,
        entry: SuiteEntry,
        seed: int,
        workspace: Path,
        config: E2EConfig,
        io: PolicyIO | None = None,
        log_path: Path | None = None,
        replay_dir: Path | None = None,
    ):
        # A private copy: start() fills in task-scaled budgets per episode.
        self.adapter, self.entry, self.seed = adapter, entry, seed
        self.config = dataclasses.replace(config)
        self.io = io or load_policy_io(adapter)
        # Platforms whose `ee` actions default to a whole planned move (RoboTwin's native cuRobo)
        # offer a stepwise mode; the harness commands one control step at a time.
        stepwise = getattr(self.io, "use_stepwise_ee", None)
        if callable(stepwise):
            stepwise()
        # The PolicyIO's ee_pose may be a flange pose; tcp_offset (metres, in the ee frame)
        # moves it to the grasp point, which is what the model sees and commands.
        self._tcp_offset = np.asarray(getattr(self.io, "tcp_offset", None) or (0, 0, 0), float)
        # Columns: approach, closing, approach x closing, in the ee frame (orientation "axes").
        approach, closing = getattr(self.io, "gripper_axes", None) or DEFAULT_GRIPPER_AXES
        self._gripper_frame = axes_to_mat(approach, closing)
        # A parallel gripper looks the same after a half turn about its approach axis; a hand
        # (PolicyIO.gripper_symmetric = False) does not: its palm would face the other way.
        self._symmetric = bool(getattr(self.io, "gripper_symmetric", True))
        self.native_step_limit: int | None = None
        embodiment = self.io.embodiment
        if "ee" not in embodiment.action_types:
            raise ValueError(f"{adapter.name}: end-to-end control needs the 'ee' action type")
        # One step of a "reach" platform is a whole move to its target (RoboTwin's take_action),
        # so motion is counted in steps, not seconds, and `duration` does not apply.
        self.reach_steps = bool(getattr(self.io, "steps_reach_target", False))
        if not embodiment.control_hz and not self.reach_steps:
            raise ValueError(f"{adapter.name}: Embodiment.control_hz is required")
        if (
            config.max_steps is None
            and config.motion_scale is None
            and type(self.io).episode_over is PolicyIO.episode_over
        ):
            raise ValueError(f"{adapter.name} has no own episode limit; set max_steps")
        self.arms = [arm.name for arm in embodiment.arms]
        self.workspace = Path(workspace)
        self.log_path = log_path
        self.record = SessionRecord()
        self.step = 0
        self.commands_used = 0
        self.finished = False
        self.outcome: EpisodeOutcome | None = None
        self.diagnostics: dict[str, Any] | None = None  # the platform's, at finish (not scored)
        # Success is judged here after every control step and never ends the episode, so the
        # model cannot read success from the episode stopping early (it ends at `finish` or a
        # budget). Tasks with terminal verification score the retained final state.
        self.first_success_step: int | None = None
        # Obstacle contacts over the episode (platforms with PolicyIO.obstacle_contacts).
        self.obstacle_summary: dict[str, Any] = {
            "has_obstacles": False,
            "first_command": None,
            "first_parts": [],
            "commands_with_contact": 0,
            "steps_by_part": {},
        }
        self._native: dict[str, Any] | None = None
        self.finish_rule: str | None = None
        self._gripper_target: dict[str, float] = {}
        self._started = 0.0
        self.mobile = config.mobility and all(
            callable(getattr(self.io, hook, None)) for hook in MOBILITY_HOOKS
        )
        if self.mobile and self.reach_steps:
            raise ValueError(f"{adapter.name}: mobility needs a timed (control_hz) platform")
        self._base_origin: tuple[np.ndarray, float] | None = None
        # Base pose and torso height held between mobility commands. The native controllers
        # re-anchor on the achieved position every step, so a zero command lets the torso
        # sink under the arm's load and the base drift when the arm pushes on something.
        self._hold: dict[str, Any] = {}
        # Per-step replay data outside the agent's workspace (xsteer/agents/e2e_replay.py).
        self.replay = None
        if replay_dir is not None:
            from xsteer.agents.e2e_replay import ReplayRecorder

            self.replay = ReplayRecorder(Path(replay_dir))

    # ------------------------------------------------------------------ lifecycle

    def start(self, *, recovery_case=None, history_condition=None) -> dict[str, Any]:
        """Reset the platform and publish the first observation."""
        (self.workspace / "obs").mkdir(parents=True, exist_ok=True)
        self.io.use_action_type("ee")
        guard = getattr(self.io, "set_ik_guard", None)
        if self.config.ik_guard_rad is not None and not callable(guard):
            raise ValueError(f"{self.adapter.name} has no IK guard (PolicyIO.set_ik_guard)")
        if callable(guard):
            guard(self.config.ik_guard_rad)
        self._started = time.monotonic()
        paper = (
            recovery_case is not None
            and self.adapter.name == "robocasa365"
            and json.loads(Path(recovery_case).read_text()).get("protocol")
            == "reset_full_experience"
        )
        entry = self.entry
        if paper:
            from platforms.robocasa365.paper_reset import prepare_entry

            entry = prepare_entry(self, recovery_case)
        self._native = self.adapter.reset(entry, self.seed)
        self._apply_task_budget()
        rule = getattr(self.io, "finish_rule", None)
        if self.config.finish_rules and callable(rule):
            self.finish_rule = rule()
        if recovery_case is not None and self.adapter.name != "robocasa365":
            from xsteer.agents.failure_history import prepare

            self._recovery_note = prepare(self, recovery_case, history_condition)
        state = self._observation()["state"]
        self._gripper_target = {
            arm: float(state[self._key(arm, "gripper")][0]) for arm in self.arms
        }
        if self.mobile:
            first = self.io.mobility_state()
            self._base_origin = (np.asarray(first["base_xy"], dtype=np.float64), first["base_yaw"])
            self._set_hold(first, torso=True)
        if paper:
            from platforms.robocasa365.paper_reset import experience

            self._recovery_note = experience(self, recovery_case, history_condition)
        elif recovery_case is not None and self.adapter.name == "robocasa365":
            from xsteer.agents.failure_history import prepare

            self._recovery_note = prepare(self, recovery_case, history_condition)
        if recovery_case is not None and self.adapter.check_success(self.entry)["success"]:
            self.first_success_step = 0
        (self.workspace / "README.md").write_text(self.readme(), encoding="utf-8")
        # Install the platform's contact probe; contacts during reset are not counted.
        probe = getattr(self.io, "obstacle_contacts", None)
        self.obstacle_summary["has_obstacles"] = (probe() if callable(probe) else None) is not None
        if self.replay is not None:
            self.replay.start(self)
        reply = self._report("start")
        if paper:
            spec = json.loads(Path(recovery_case).read_text())
            if spec.get("camera_snapshot"):
                from platforms.robocasa365.paper_reset import align_start

                frozen = Path(spec["camera_snapshot"])
                evidence = align_start(self.workspace, frozen)
                (self.workspace.parent / "camera_check.json").write_text(json.dumps(evidence))
                self._pinned_start_images = frozen
        if recovery_case is not None and self.adapter.name == "robocasa365" and not paper:
            from platforms.robocasa365.branch_images import bind

            self._pinned_start_images = bind(
                recovery_case, self.workspace.parent, workspace=self.workspace
            )
        self._log("start", {}, reply)
        return reply

    def _drain_contacts(self) -> dict[str, dict[str, int]] | None:
        """Obstacle contacts since the last call, grouped by body part (diagnostics only).

        PolicyIO.obstacle_contacts() returns {body: physics steps} (None: no obstacles);
        PolicyIO.body_part(name) groups bodies into gripper / arm / object. The result goes
        into the command log and the episode's obstacle summary, never to the model.
        """
        probe = getattr(self.io, "obstacle_contacts", None)
        found = probe() if callable(probe) else None
        if not found:
            return None
        part_of = getattr(self.io, "body_part", None)
        grouped: dict[str, dict[str, int]] = {}
        for body, steps in sorted(found.items()):
            part = part_of(body) if callable(part_of) else "other"
            grouped.setdefault(part, {})[body] = int(steps)
        command = len(self.record.commands)  # index of the log line this belongs to
        summary = self.obstacle_summary
        if summary["first_command"] is None:
            summary["first_command"] = command
            summary["first_parts"] = sorted(grouped)
        summary["commands_with_contact"] += 1
        for part, bodies in grouped.items():
            summary["steps_by_part"][part] = summary["steps_by_part"].get(part, 0) + sum(
                bodies.values()
            )
        return grouped

    def _apply_task_budget(self) -> None:
        """Scale the motion and command budgets with the task's native step limit."""
        limit = getattr(self.io, "native_step_limit", None)
        native = limit() if callable(limit) else None
        self.native_step_limit = native
        config = self.config
        if config.motion_scale is not None:
            if not native:
                raise ValueError(f"{self.adapter.name}: motion_scale needs a native step limit")
            config.max_steps = int(round(native * config.motion_scale))
        lift = getattr(self.io, "set_step_limit", None)
        if native and config.max_steps and config.max_steps > native and callable(lift):
            lift(config.max_steps)  # the platform would otherwise end the episode at its own limit
        if config.max_commands is None:
            base = (
                min(MAX_AUTO_CALLS, max(MIN_AUTO_CALLS, round(native / STEPS_PER_AUTO_CALL)))
                if native
                else DEFAULT_MAX_CALLS
            )
            config.max_commands = min(HARD_MAX_CALLS, int(round(base * config.command_scale)))

    @property
    def instruction(self) -> str:
        # A platform may give a per-episode sentence that is more specific than the entry's.
        if episode := getattr(self.adapter, "episode_instruction", None):
            return str(episode)
        if self.entry.instruction:
            return self.entry.instruction
        native = (self._native or {}).get("instruction")
        if isinstance(native, (list, tuple)):
            native = native[0] if native else None
        return str(native or "")

    def handle(self, command: str | dict[str, Any]) -> dict[str, Any]:
        """Run one robot command. `command` is a line such as 'move_eef x=0.3 gripper=close'."""
        try:
            name, args = parse_command(command)
        except ValueError as err:
            return {"ok": False, "error": str(err)}
        if name == "help":
            return {"ok": True, "text": self.readme()}
        if name == "status":
            return self._budget_first(self._report("status") | {"finished": self.finished})
        if self.finished:
            return {"ok": False, "error": "The episode is over. Stop now."}
        if name in ("finish", "done", "give_up"):
            reply = self._finish(args.get("reason", name))
            self._log(name, args, reply)
            return reply
        commands = ("observe", "move_eef") + (("move_base", "torso") if self.mobile else ())
        if name not in commands:
            return {"ok": False, "error": f"unknown command {name!r}; run `help`"}
        if name != "observe" or self.config.max_information_calls is None:
            self.commands_used += 1
        if name == "observe":
            reply = self._report("observe")
        elif name == "move_base":
            reply = self._move_base(args)
        elif name == "torso":
            reply = self._torso(args)
        else:
            reply = self._move(args)
        if not self.finished and (
            self.commands_used >= self.config.max_commands or self._out_of_steps()
        ):
            if self.commands_used >= self.config.max_commands:
                why = "command budget used up"
            elif self.config.max_steps is not None and self.step >= self.config.max_steps:
                why = "motion budget used up"
            else:
                why = "the platform ended the episode"
            reply["episode_ended"] = self._finish(f"{why} (automatic)")
        reply = self._budget_first(reply)
        self._log(name, args, reply)
        return reply

    def _settle_after_finish(self) -> int:
        """Hold still for the platform's success window before the final check.

        Some success checks need the scene to stay settled for a while (RoboTwin's Motion and
        Composition variants: 125 physics steps after release). A policy keeps acting and fills
        that window; a model that calls finish right after letting go would not, so the
        harness holds the arms still for PolicyIO.settle_steps_after_finish steps first. These
        steps do not count against the model's budget; a success during them counts.
        """
        steps = int(getattr(self.io, "settle_steps_after_finish", 0) or 0)
        if not steps:
            return 0
        set_limit = getattr(self.io, "set_step_limit", None)
        limit = self.io.native_step_limit() if callable(set_limit) else None
        if limit is not None and limit < self.step + steps + 1:
            set_limit(self.step + steps + 1)
        state = self._observation()["state"]
        poses = {a: np.asarray(state[self._key(a, "ee_pose")]) for a in self.arms}
        done = 0
        for _ in range(steps):
            self._act(poses)
            done += 1
        return done

    def _finish(self, reason: str) -> dict[str, Any]:
        settled = self._settle_after_finish()
        final_eval = getattr(self.adapter, "uses_final_success", False)
        if final_eval:
            result = self.adapter.finish_evaluation(self.entry, self.step, self.first_success_step)
            self.first_success_step = result["first_success_step"]
        else:
            result = self.adapter.check_success(self.entry)
        result.update(getattr(self, "recovery_protocol", {}))
        at_finish = bool(result["success"])
        if at_finish and self.first_success_step is None:
            self.first_success_step = self.step
        self.finished = True
        self.record.finish_reason = reason
        # Task diagnostics (e.g. trap_fired, manner_adopted) go to the outcome file, never
        # into the rubric: progress counts the rubric's booleans.
        self.diagnostics = (
            _json_safe(result.get("diagnostics")) if "diagnostics" in result else None
        )
        rubric = _json_safe(result.get("rubric", {}))
        rubric.update(
            overall_success=at_finish,
            ever_success=self.first_success_step is not None,
            success_at_finish=at_finish,
            first_success_step=self.first_success_step,
            settle_steps=settled,
        )
        # Secondary metric where the platform has one (RoboDojo): the task done, only the
        # final arms-home / grippers-open requirement missed.
        lenient = getattr(self.io, "success_without_finish", None)
        if callable(lenient):
            rubric["success_without_finish"] = bool(
                self.first_success_step is not None or lenient()
            )
        self.outcome = EpisodeOutcome(
            success=at_finish if final_eval else self.first_success_step is not None,
            evaluation={k: v for k, v in result.items() if k not in {"success", "rubric"}},
            rubric=rubric,
            steps=self.step,
            s1_calls=self.commands_used,
            wall_s=time.monotonic() - self._started,
        )
        return {"ok": True, "episode_over": True, "note": "The episode is over. Stop now."}

    # ------------------------------------------------------------------ motion

    @property
    def move_args(self) -> tuple[str, ...]:
        return (
            COMMON_MOVE_ARGS[:4]
            + ORIENTATION_ARGS[self.config.orientation]
            + (COMMON_MOVE_ARGS[4:])
        )

    def _move(self, args: dict[str, str]) -> dict[str, Any]:
        unknown = set(args) - set(self.move_args)
        if unknown:
            hint = ""
            if unknown & {k for v in ORIENTATION_ARGS.values() for k in v}:
                hint = f" (orientation: {', '.join(ORIENTATION_ARGS[self.config.orientation])})"
            return self._error(
                f"unknown argument(s) {sorted(unknown)}; use {', '.join(self.move_args)}{hint}"
            )
        arm = args.get("arm", self.arms[0] if len(self.arms) == 1 else None)
        if arm not in self.arms:
            return self._error(f"arm must be one of {self.arms}")
        number_args = ("x", "y", "z", "duration")
        if self.config.orientation != "axes":
            number_args += ORIENTATION_ARGS[self.config.orientation]
        try:
            numbers = {k: float(args[k]) for k in number_args if k in args}
            opening = _gripper_opening(args["gripper"]) if "gripper" in args else None
            vectors = {k: _parse_direction(args[k]) for k in ("approach", "closing") if k in args}
        except ValueError as err:
            return self._error(str(err))
        if not np.isfinite(list(numbers.values()) or [0.0]).all():
            return self._error("numbers must be finite")
        turning = any(k in args for k in ORIENTATION_ARGS[self.config.orientation])
        moving = turning or any(k in numbers for k in ("x", "y", "z"))
        if not moving and opening is None:
            return self._error("give a target (x, y, z and an orientation) and/or gripper")

        state = self._observation()["state"]
        # `poses` holds what the platform takes (its ee_pose); targets and errors are TCP poses.
        poses = {a: np.asarray(state[self._key(a, "ee_pose")]) for a in self.arms}
        current = self._to_tcp(poses[arm])
        target_pos = np.array([numbers.get(k, current[i]) for i, k in enumerate("xyz")])
        try:
            rotation = self._target_rotation(quat_to_mat(current[3:]), numbers, vectors)
        except ValueError as err:
            return self._error(str(err))
        target = np.r_[target_pos, mat_to_quat(rotation)]
        distance = float(np.linalg.norm(target_pos - current[:3]))
        if distance > self.config.max_step_displacement + self.config.step_slack_m + 1e-9:
            return self._error(
                f"target rejected: it is {distance:.3f} m from the current position, more than "
                f"{self.config.max_step_displacement:.2f} m per command; the arm did not move"
            )
        if self.reach_steps:
            if "duration" in numbers:
                return self._error("duration is not used on this robot; leave it out")
            hz, timeout = 1.0, float(self.config.reach_attempts)  # one "second" per step
            # One RoboTwin step moves the fingers only part of the way (about 40% of a full
            # close); keep stepping until the measured opening stops changing.
            gripper_steps, gripper_still = self.config.reach_gripper_steps, 1
        else:
            hz = float(self.io.embodiment.control_hz)
            timeout = min(
                numbers.get("duration", self.config.move_timeout_s), self.config.move_timeout_s
            )
            if timeout <= 0:
                return self._error("duration must be positive")
            gripper_steps = max(1, int(round(self.config.gripper_timeout_s * hz)))
            gripper_still = 3

        poses[arm] = self._from_tcp(target)
        reply: dict[str, Any] = {"ok": True}
        steps = 0
        with self._cameras_off():
            if moving:
                settled = 0
                previous = current[:3]
                final = poses[arm]
                ramp = self._ramp(current, target, hz)
                for i in range(len(ramp) + max(1, int(round(timeout * hz)))):
                    if self._out_of_steps():
                        break
                    poses[arm] = self._from_tcp(ramp[i]) if i < len(ramp) else final
                    self._act(poses)
                    steps += 1
                    blocked = self._ik_blocked(arm)
                    if blocked:
                        reply["blocked"] = blocked
                        break
                    pose = self._to_tcp(self._observation()["state"][self._key(arm, "ee_pose")])
                    speed = float(np.linalg.norm(pose[:3] - previous))
                    previous = pose[:3]
                    close = _pose_error(target, pose)
                    inside = (
                        close[0] <= self.config.position_tolerance
                        and close[1] <= self.config.rotation_tolerance_deg
                    )
                    settled = settled + 1 if inside and speed < self.config.settle_speed else 0
                    if settled >= 2 or (self.reach_steps and (inside or self._stuck())):
                        break
                pose = self._to_tcp(self._observation()["state"][self._key(arm, "ee_pose")])
                error = _pose_error(target, pose)
                reply["arrived"] = bool(
                    error[0] <= self.config.position_tolerance
                    and error[1] <= self.config.rotation_tolerance_deg
                )
                reply["stopped_from_target"] = {
                    "cm": round(100 * error[0], 1),
                    "deg": round(error[1], 1),
                }
                limit = self._reach_limit(arm)
                if limit:
                    reply["reach_limit"] = limit
            if opening is not None and not self._out_of_steps():
                self._gripper_target[arm] = opening
                last = self._gripper_measured(arm)
                still = 0
                for _ in range(gripper_steps):
                    if self._out_of_steps():
                        break
                    self._act(poses)
                    steps += 1
                    now = self._gripper_measured(arm)
                    still = still + 1 if abs(now - last) < 0.002 else 0
                    last = now
                    if still >= gripper_still:
                        break
        reply["control_steps"] = steps
        reply.update(self._report("move_eef"))
        return reply

    def _ramp(self, start: np.ndarray, target: np.ndarray, hz: float) -> list[np.ndarray]:
        """Intermediate TCP poses (excluding the target) under max_ee_speed; [] without one."""
        speed = self.config.max_ee_speed
        if speed is None or self.reach_steps:
            return []
        q0, q1 = np.asarray(start[3:], float), np.asarray(target[3:], float)
        if float(q0 @ q1) < 0:
            q1 = -q1
        angle = np.degrees(2 * np.arccos(np.clip(abs(float(q0 @ q1)), -1.0, 1.0)))
        distance = float(np.linalg.norm(target[:3] - start[:3]))
        cruise = max(distance / speed, angle / self.config.max_ee_turn_deg_s)  # s at full speed
        progress, total = _motion_profile(cruise, self.config.ee_accel_s)
        n = int(np.ceil(total * hz))
        poses = []
        for k in range(1, n):
            a = progress(k * total / n)
            dot = np.clip(float(q0 @ q1), -1.0, 1.0)
            theta = np.arccos(dot)
            if theta < 1e-6:
                q = q0
            else:
                q = (np.sin((1 - a) * theta) * q0 + np.sin(a * theta) * q1) / np.sin(theta)
            poses.append(np.r_[(1 - a) * start[:3] + a * target[:3], q / np.linalg.norm(q)])
        return poses

    def _target_rotation(
        self, current: np.ndarray, numbers: dict[str, float], vectors: dict[str, np.ndarray]
    ) -> np.ndarray:
        """Target ee rotation from the orientation arguments; omitted ones keep their value."""
        mode = self.config.orientation
        if mode == "rpy":
            rpy = mat_to_rpy(current)
            names = ("roll", "pitch", "yaw")
            return rpy_to_mat(
                [np.radians(numbers[k]) if k in numbers else rpy[i] for i, k in enumerate(names)]
            )
        if mode == "quat":
            quat = [numbers[k] for k in ORIENTATION_ARGS["quat"] if k in numbers]
            if not quat:
                return current
            if len(quat) != 4:
                raise ValueError("give all four of qw, qx, qy, qz, or none")
            if np.linalg.norm(quat) < 1e-6:
                raise ValueError("the quaternion must not be zero")
            return quat_to_mat(quat)
        gripper = current @ self._gripper_frame
        approach = vectors.get("approach", gripper[:, 0])
        closing = vectors.get("closing", gripper[:, 1])
        if "approach" in vectors and "closing" not in vectors:
            # Keep the closing direction as close to the current one as the new approach allows.
            closing = closing - approach * float(approach @ closing)
            if np.linalg.norm(closing) < 0.2:  # the old closing nearly along the new approach
                closing = gripper[:, 2] - approach * float(approach @ gripper[:, 2])
        elif abs(float(approach @ closing)) > np.cos(np.radians(MIN_AXES_ANGLE_DEG)):
            angle = np.degrees(np.arccos(np.clip(abs(float(approach @ closing)), 0, 1)))
            raise ValueError(
                f"approach and closing must be perpendicular (they are {angle:.0f} deg apart); "
                "give both, or turn the closing direction with the approach"
            )
        target = axes_to_mat(approach, closing)
        # A parallel gripper is the same after a half turn about its approach axis: take the
        # closing sign nearer the current orientation (closing=+x from closing=-x is no turn,
        # not a half turn the wrist may not manage).
        if self._symmetric and _rotation_angle(gripper, target @ HALF_TURN) < _rotation_angle(
            gripper, target
        ):
            target = target @ HALF_TURN
        return target @ self._gripper_frame.T

    # ------------------------------------------------------------------ base and torso

    def _held_poses(self) -> dict[str, np.ndarray]:
        state = self._observation()["state"]
        return {a: np.asarray(state[self._key(a, "ee_pose")]) for a in self.arms}

    @staticmethod
    def _numbers(args: dict[str, str], allowed: tuple[str, ...]) -> dict[str, float]:
        unknown = set(args) - set(allowed)
        if unknown:
            raise ValueError(f"unknown argument(s) {sorted(unknown)}; use {', '.join(allowed)}")
        numbers = {k: float(v) for k, v in args.items()}
        if not np.isfinite(list(numbers.values()) or [0.0]).all():
            raise ValueError("numbers must be finite")
        if numbers.get("duration", 1.0) <= 0:
            raise ValueError("duration must be positive")
        return numbers

    def _move_base(self, args: dict[str, str]) -> dict[str, Any]:
        cfg = self.config
        try:
            numbers = self._numbers(args, BASE_ARGS)
        except ValueError as err:
            return self._error(str(err))
        forward, left, turn = (numbers.get(k, 0.0) for k in ("forward", "left", "turn"))
        if not any(k in numbers for k in ("forward", "left", "turn")):
            return self._error("give forward, left and/or turn")
        if np.hypot(forward, left) > cfg.max_base_move_m + 1e-9:
            return self._error(
                f"move rejected: {np.hypot(forward, left):.2f} m is more than "
                f"{cfg.max_base_move_m:.2f} m per command; the base did not move"
            )
        if abs(turn) > cfg.max_base_turn_deg + 1e-9:
            return self._error(
                f"move rejected: |turn| is more than {cfg.max_base_turn_deg:g} degrees per "
                "command; the base did not move"
            )
        hz = float(self.io.embodiment.control_hz)
        timeout = min(numbers.get("duration", cfg.base_timeout_s), cfg.base_timeout_s)

        start = self.io.mobility_state()
        xy0, yaw0 = np.asarray(start["base_xy"]), start["base_yaw"]
        target_xy = xy0 + _rot2(yaw0) @ np.array([forward, left])
        target_yaw = yaw0 + np.radians(turn)
        tol_rad = np.radians(cfg.base_rotation_tolerance_deg)
        slow = np.array(
            [cfg.base_slowdown_m, cfg.base_slowdown_m, np.radians(cfg.base_slowdown_deg)]
        )
        poses = self._held_poses()
        stall_steps = max(2, int(round(cfg.base_stall_s * hz)))
        history: list[np.ndarray] = []  # |error| per step: forward, left, turn
        blocked = stalled = False
        steps = 0
        with self._cameras_off():
            for _ in range(max(1, int(round(timeout * hz)))):
                if self._out_of_steps():
                    break
                now = self.io.mobility_state()
                xy, yaw = np.asarray(now["base_xy"]), now["base_yaw"]
                error = np.r_[_rot2(-yaw) @ (target_xy - xy), _wrap(target_yaw - yaw)]
                history.append(np.abs(error))
                if (
                    np.linalg.norm(error[:2]) <= cfg.base_position_tolerance
                    and abs(error[2]) <= tol_rad
                ):
                    if (
                        len(history) < 2
                        or np.linalg.norm(history[-2][:2] - history[-1][:2]) < 0.002
                    ):
                        break
                if len(history) > stall_steps:
                    past = history[-1 - stall_steps]
                    if np.linalg.norm(past[:2]) - np.linalg.norm(history[-1][:2]) < 0.01 and past[
                        2
                    ] - history[-1][2] < np.radians(1.0):
                        stalled = True
                        blocked = (
                            np.linalg.norm(error[:2]) > 3 * cfg.base_position_tolerance
                            or abs(error[2]) > 3 * tol_rad
                        )
                        break
                command = _limit_vector(error / slow)
                peak = np.abs(command).max()
                if 0 < peak < cfg.base_min_command:
                    command = command * (cfg.base_min_command / peak)
                self._act(poses, base=command)
                steps += 1
            for _ in range(5):  # let the base come to rest
                if self._out_of_steps():
                    break
                self._act(poses, base=np.zeros(3))
                steps += 1
        end = self.io.mobility_state()
        self._set_hold(end)  # hold where it stopped (not the target: it may be in a wall)
        xy, yaw = np.asarray(end["base_xy"]), end["base_yaw"]
        moved = _rot2(-yaw0) @ (xy - xy0)
        error_xy = float(np.linalg.norm(target_xy - xy))
        error_deg = float(np.degrees(abs(_wrap(target_yaw - yaw))))
        arrived = (
            error_xy <= cfg.base_position_tolerance and error_deg <= cfg.base_rotation_tolerance_deg
        )
        if arrived:
            why = "arrived"
        elif blocked:
            why = "blocked: the base stopped making progress (probably a collision)"
        elif stalled:
            why = "stopped just short of the target"
        elif self._out_of_steps():
            why = "motion budget used up"
        else:
            why = "duration elapsed"
        reply: dict[str, Any] = {
            "ok": True,
            "arrived": bool(arrived),
            "moved": {
                "forward_m": round(float(moved[0]), 3),
                "left_m": round(float(moved[1]), 3),
                "turn_deg": round(float(np.degrees(_wrap(yaw - yaw0))), 1),
            },
            "stopped_from_target": {"cm": round(100 * error_xy, 1), "deg": round(error_deg, 1)},
            "stopped_because": why,
            "control_steps": steps,
        }
        reply.update(self._report("move_base"))
        return reply

    def _torso(self, args: dict[str, str]) -> dict[str, Any]:
        cfg = self.config
        try:
            numbers = self._numbers(args, TORSO_ARGS)
        except ValueError as err:
            return self._error(str(err))
        if "height" not in numbers:
            return self._error("give height=<metres>")
        low, high = self.io.mobility_limits()["torso_range_m"]
        height = numbers["height"]
        if not low - 1e-9 <= height <= high + 1e-9:
            return self._error(f"height must be in [{low:g}, {high:g}] m; the torso did not move")
        hz = float(self.io.embodiment.control_hz)
        timeout = min(numbers.get("duration", cfg.torso_timeout_s), cfg.torso_timeout_s)
        poses = self._held_poses()
        steps = 0
        last = self.io.mobility_state()["torso_m"]
        with self._cameras_off():
            for _ in range(max(1, int(round(timeout * hz)))):
                if self._out_of_steps():
                    break
                self._act(poses, torso=height - last)
                steps += 1
                now = self.io.mobility_state()["torso_m"]
                done = abs(height - now) <= cfg.torso_tolerance and abs(now - last) < 0.001
                last = now
                if done:
                    break
        self._hold["torso"] = last
        reply: dict[str, Any] = {
            "ok": True,
            "arrived": bool(abs(height - last) <= cfg.torso_tolerance),
            "stopped_from_target_cm": round(100 * abs(height - last), 1),
            "control_steps": steps,
        }
        reply.update(self._report("torso"))
        return reply

    def _set_hold(self, state: dict[str, Any], torso: bool = False) -> None:
        self._hold["xy"] = np.asarray(state["base_xy"], dtype=np.float64).copy()
        self._hold["yaw"] = float(state["base_yaw"])
        if torso:
            self._hold["torso"] = float(state["torso_m"])

    def _mobility_command(
        self, native: np.ndarray, base: np.ndarray | None, torso: float | None
    ) -> np.ndarray:
        """Add base and torso commands; hold the base pose and torso height when not given."""
        now = self.io.mobility_state() if base is None or torso is None else None
        if base is None:  # proportional, no minimum command: small errors give way to friction
            error = np.r_[
                _rot2(-now["base_yaw"]) @ (self._hold["xy"] - np.asarray(now["base_xy"])),
                _wrap(self._hold["yaw"] - now["base_yaw"]),
            ]
            cfg = self.config
            slow = np.array([cfg.base_slowdown_m] * 2 + [np.radians(cfg.base_slowdown_deg)])
            base = _limit_vector(error / slow)
        if torso is None:
            torso = self._hold["torso"] - now["torso_m"]
        return self.io.with_mobility(native, base=base, torso=torso)

    @contextmanager
    def _cameras_off(self) -> Iterator[None]:
        """Skip camera rendering on intermediate steps when the platform offers it."""
        toggle = getattr(self.io, "set_cameras", None)
        if toggle is None or getattr(self.replay, "video", None) is not None:
            yield
            return
        toggle(False)
        try:
            yield
        finally:
            toggle(True)
            self._native = self.io.refresh_observation()

    def _ik_blocked(self, arm: str) -> str | None:
        """Why the platform's IK guard held the arm on the last step, if it did."""
        probe = getattr(self.io, "ik_blocked", None)
        reason = (probe() or {}).get(arm) if callable(probe) else None
        return IK_BLOCKED_TEXT.get(reason, reason) if reason else None

    def _stuck(self) -> bool:
        """True when the platform's IK could not move any arm along the commanded line."""
        describe = getattr(self.io, "describe_last_move", None)
        notes = describe() if callable(describe) else None
        return bool(notes) and all(note.get("reached", 1.0) == 0.0 for note in notes.values())

    def _reach_limit(self, arm: str) -> str | None:
        """Tell the model when only part of the straight line to its target is reachable."""
        describe = getattr(self.io, "describe_last_move", None)
        note = (describe() or {}).get(arm) if callable(describe) else None
        if not note:
            return None
        return (
            f"the straight line to the target leaves the arm's reach "
            f"({note.get('stopped_by', 'kinematics')}); the arm stopped where it could go "
            "no further"
        )

    def _gripper_measured(self, arm: str, state: dict[str, Any] | None = None) -> float:
        """The fingers' measured opening in [0, 1].

        The standard observation's gripper value is the command on some platforms (RoboTwin
        reports the drive target; RoboDojo the last command once one is issued), so a
        PolicyIO that can read the finger joints offers measured_gripper(); otherwise the
        observation's value is used.
        """
        measured = getattr(self.io, "measured_gripper", None)
        if callable(measured):
            return float(measured()[arm])
        state = state if state is not None else self._observation()["state"]
        return float(state[self._key(arm, "gripper")][0])

    def _act(
        self,
        poses: dict[str, np.ndarray],
        base: np.ndarray | None = None,
        torso: float | None = None,
    ) -> None:
        action = {}
        for arm in self.arms:
            action[self._key(arm, "ee_pose")] = poses[arm]
            action[self._key(arm, "gripper")] = np.array([self._gripper_target[arm]])
        _, action = validate_action(action, self.io.embodiment)
        # Platforms that end (RoboDojo) or freeze (RoboTwin) the episode on their own success
        # check keep running inside this hook; policy evaluation does not use it.
        hold = getattr(self.io, "continue_after_success", None)
        with hold() if callable(hold) else nullcontext():
            native = self.io.action_from_standard(action)
            if self.mobile:
                native = self._mobility_command(native, base, torso)
            self._native = self.adapter.step(native)
        probe = getattr(self.io, "after_control_step", None)  # per-step diagnostics
        if callable(probe):
            probe()
        self.step += 1
        if self.first_success_step is None and (
            getattr(self.io, "success_during_step", False)
            or self.adapter.check_success(self.entry)["success"]
        ):
            self.first_success_step = self.step
        if self.replay is not None:
            self.replay.step(self, native, action)

    def close_replay(self) -> Path | None:
        """Write the replay files once the episode is over (after its last command is logged)."""
        if self.replay is None:
            return None
        self.replay.close(self)
        return self.replay.directory

    def _out_of_steps(self) -> bool:
        limit = self.config.max_steps
        return (limit is not None and self.step >= limit) or self.io.episode_over()

    # ------------------------------------------------------------------ observations

    def _key(self, arm: str, name: str) -> str:
        return self.io.embodiment.prefix(arm) + name

    def _to_tcp(self, pose) -> np.ndarray:
        """Platform ee_pose (xyz + wxyz) -> grasp-point pose."""
        pose = np.asarray(pose, dtype=np.float64).copy()
        if self._tcp_offset.any():
            pose[:3] = pose[:3] + quat_to_mat(pose[3:]) @ self._tcp_offset
        return pose

    def _from_tcp(self, pose) -> np.ndarray:
        """Grasp-point pose -> the platform's ee_pose."""
        pose = np.asarray(pose, dtype=np.float64).copy()
        if self._tcp_offset.any():
            pose[:3] = pose[:3] - quat_to_mat(pose[3:]) @ self._tcp_offset
        return pose

    def _observation(self) -> dict[str, Any]:
        return build_observation(
            self.io, self._native, step=self.step, instruction=self.entry.instruction
        )

    def _report(self, tag: str) -> dict[str, Any]:
        obs = self._observation()
        state = obs["state"]
        stem = f"obs/s{self.step:05d}_{tag}"
        images = {}
        for camera, image in obs["images"].items():
            path = f"{stem}_{camera}.jpg"
            pinned = getattr(self, "_pinned_start_images", None) if self.step == 0 else None
            if pinned is not None:
                (self.workspace / path).write_bytes(
                    (pinned / f"s00000_start_{camera}.jpg").read_bytes()
                )
            else:
                _save_jpeg(self.workspace / path, image, self.config.image_quality)
            images[camera] = path
        arms = {}
        for arm in self.arms:
            pose = self._to_tcp(state[self._key(arm, "ee_pose")])
            arms[arm] = {"ee_position_m": [round(float(v), 4) for v in pose[:3]]}
            arms[arm].update(self._orientation_fields(quat_to_mat(pose[3:])))
            arms[arm]["gripper_opening"] = round(self._gripper_measured(arm, state), 3)
            joints = state.get(self._key(arm, "joint_pos"))
            if joints is not None:
                arms[arm]["joint_pos_rad"] = [round(float(v), 4) for v in joints]
        report = {
            "images": images,
            "state": arms if len(arms) > 1 else arms[self.arms[0]],
            "budget_left": self.budget_left(),
        }
        if self.mobile and self._base_origin is not None:
            now = self.io.mobility_state()
            origin_xy, origin_yaw = self._base_origin
            xy = _rot2(-origin_yaw) @ (np.asarray(now["base_xy"]) - origin_xy)
            report["base"] = {
                "x_m": round(float(xy[0]), 3),
                "y_m": round(float(xy[1]), 3),
                "yaw_deg": round(float(np.degrees(_wrap(now["base_yaw"] - origin_yaw))), 1),
                "torso_height_m": round(float(now["torso_m"]), 3),
            }
        # Platform body state the model needs to read its view (GR1: the waist turns the camera).
        body = getattr(self.io, "e2e_body_state", None)
        if callable(body):
            report["body"] = body()
        (self.workspace / f"{stem}_state.json").write_text(json.dumps(report, indent=1))
        return report

    def _orientation_fields(self, rotation: np.ndarray) -> dict[str, list[float]]:
        mode = self.config.orientation
        if mode == "rpy":
            return {"ee_rpy_deg": [_round(np.degrees(v), 1) for v in mat_to_rpy(rotation)]}
        if mode == "quat":
            return {"ee_quat_wxyz": [_round(v, 4) for v in mat_to_quat(rotation)]}
        gripper = rotation @ self._gripper_frame
        return {
            "ee_approach": [_round(v, 3) for v in gripper[:, 0]],
            "ee_closing": [_round(v, 3) for v in gripper[:, 1]],
        }

    def budget_left(self) -> dict[str, Any]:
        left: dict[str, Any] = {"robot_commands": self.config.max_commands - self.commands_used}
        if self.config.max_steps is not None:
            left["motion_steps"] = self.config.max_steps - self.step
            if not self.reach_steps:
                hz = float(self.io.embodiment.control_hz)
                left["motion_seconds"] = round(left["motion_steps"] / hz, 1)
        return left

    def _budget_first(self, reply: dict[str, Any]) -> dict[str, Any]:
        """Open every reply with what is left, and warn when a budget runs low.

        Models often do not track the motion budget and work slowly until it cuts them off
        halfway; running out that way says little about the model, so the budget is the first
        thing in each reply instead of a field after the state.
        """
        if "budget_left" not in reply or self.finished:
            return reply
        cfg = self.config
        left = self.budget_left()
        parts, warnings = [], []
        if cfg.max_steps is not None:
            steps = left["motion_steps"]
            share = steps / cfg.max_steps if cfg.max_steps else 0.0
            text = f"{steps} of {cfg.max_steps} motion steps left ({share:.0%}"
            text += f", {left['motion_seconds']:g} s)" if "motion_seconds" in left else ")"
            parts.append(text)
            if share <= 0.25:
                per_move = (
                    cfg.reach_attempts
                    if self.reach_steps
                    else int(round(cfg.move_timeout_s * float(self.io.embodiment.control_hz)))
                )
                warnings.append(
                    f"motion budget low: {steps} steps left, and one move can use up to "
                    f"{per_move} even if it does not arrive; do what completes the task now, "
                    "or finish"
                )
        commands = left["robot_commands"]
        parts.append(f"{commands} of {cfg.max_commands} robot commands left")
        if commands <= 0.25 * cfg.max_commands:
            warnings.append(f"command budget low: {commands} robot commands left")
        head: dict[str, Any] = {"budget": "; ".join(parts)}
        if warnings:
            head["budget_warning"] = "; ".join(warnings)
        return head | reply

    def _error(self, message: str) -> dict[str, Any]:
        return {"ok": False, "error": message} | self._report("rejected")

    def _log(self, name: str, args: dict[str, Any], reply: dict[str, Any]) -> None:
        entry = {"t": time.time(), "step": self.step, "command": name, "args": args, "reply": reply}
        contacts = self._drain_contacts()
        if contacts:
            entry["obstacle_contacts"] = contacts  # diagnostics, not part of the reply
        self.record.commands.append(entry)
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(_json_safe(entry)) + "\n")

    # ------------------------------------------------------------------ instructions

    def readme(self) -> str:
        multi = len(self.arms) > 1
        budget = f"- at most {self.config.max_commands} robot commands (status and help are free);"
        if self.config.max_information_calls is not None:
            budget = (
                f"- at most {self.config.max_commands} robot movements; "
                f"up to {self.config.max_information_calls} separate information calls "
                "(observe/status/help, shell, image viewing); finish is available separately;"
            )
        if self.config.max_steps is not None and self.reach_steps:
            budget += (
                f"\n- at most {self.config.max_steps} motion steps in total (a move takes 1 to "
                f"{self.config.reach_attempts})."
            )
        elif self.config.max_steps is not None:
            hz = float(self.io.embodiment.control_hz)
            budget += (
                f"\n- at most {self.config.max_steps} control steps of robot motion in total "
                f"({hz:g} steps per second, {self.config.max_steps / hz:.0f} s). This usually "
                "runs out before the commands: every move uses control steps until it arrives or "
                f"its duration ends (up to {self.config.move_timeout_s * hz:.0f} steps), also "
                "when it stops short, so plan the whole task to fit; every reply says how many "
                "steps a move used (control_steps)."
            )
        move_args = "[gripper=..]" if self.reach_steps else "[gripper=..] [duration=..]"
        move_rule = (
            REACH_MOVE_RULE.format(attempts=self.config.reach_attempts)
            if self.reach_steps
            else TIMED_MOVE_RULE.format(timeout=f"{self.config.move_timeout_s:g}")
            + (
                RAMP_MOVE_RULE.format(
                    speed=f"{self.config.max_ee_speed:g}",
                    turn=f"{self.config.max_ee_turn_deg_s:g}",
                )
                if self.config.max_ee_speed is not None
                else ""
            )
            + (GUARD_MOVE_RULE if self.config.ik_guard_rad is not None else "")
        )
        mode = self.config.orientation
        # Hands (PolicyIO.e2e_hand) replace the parallel-gripper wording.
        hand = getattr(self.io, "e2e_hand", None) or {}
        orientation_obs, orientation_rule = ORIENTATION_OBS[mode], ORIENTATION_RULE[mode]
        if mode == "axes" and hand:
            orientation_obs = ORIENTATION_OBS_HAND.format(closing=hand["closing"])
            orientation_rule = ORIENTATION_RULE_HAND
        mobility = ""
        if self.mobile:
            low, high = self.io.mobility_limits()["torso_range_m"]
            mobility = MOBILITY_README.format(
                low=f"{low:g}",
                high=f"{high:g}",
                max_move=f"{self.config.max_base_move_m:g}",
                max_turn=f"{self.config.max_base_turn_deg:g}",
                timeout=f"{self.config.base_timeout_s:g}",
            )
        return README.format(
            mobility=mobility,
            orientation_obs=orientation_obs,
            orientation_args=" ".join(f"[{k}=..]" for k in ORIENTATION_ARGS[mode]),
            orientation_rule=orientation_rule,
            move_args=move_args,
            move_rule=move_rule,
            arms=(
                f"Arms: {', '.join(self.arms)}. Name the arm in every move (arm=...)."
                if multi
                else "The robot has one arm with a parallel gripper."
            )
            + (f"\n{hand['description']}" if hand.get("description") else ""),
            instruction=self.instruction + (f"\n\n{self.finish_rule}" if self.finish_rule else ""),
            budget=budget,
            status_cost="free"
            if self.config.max_information_calls is None
            else "one information call",
            ending_budget="a\nbudget"
            if self.config.max_information_calls is None
            else "the movement, physical or emergency total budget",
            cameras=", ".join(f"'{c}'" for c in self.io.embodiment.cameras),
            arm_arg="arm=.. " if multi else "",
            frame=getattr(self.io, "e2e_frame", None) or "the robot-base frame",
            max_move=f"{self.config.max_step_displacement:.2f}",
        ) + getattr(self, "_recovery_note", "")


README = """\
# Robot task

You control a robot in a physics simulation, only through robot commands (one at a time).
{arms}

## Task
{instruction}

## Ending
Run `finish reason="..."` when you are done or want to stop. The episode also ends when {ending_budget} is used up. You get one attempt; the environment judges the result after the end.

## Budget
{budget}
Every reply starts with what is left (`budget`) and warns when a budget runs low
(`budget_warning`). When the episode ends on a budget, unfinished work counts as not done.

## Observations
Every robot command writes new camera images ({cameras}) into obs/ and prints their paths,
together with the end-effector state, all in {frame}:
- ee_position_m = [x, y, z] of the gripper's grasp point in metres;
{orientation_obs}
- gripper_opening = measured finger opening from 0 (closed) to 1 (fully open); fingers
  closed on an object stop above 0;
- joint_pos_rad = arm joint angles (read-only).

## Commands
  status        task, budget, current state and images ({status_cost})
  observe       new images and state without moving
  move_eef {arm_arg}[x=..] [y=..] [z=..] {orientation_args} {move_args}
        move the grasp point to an absolute target (same frame as ee_position_m, metres);
        {orientation_rule}
        omitted values keep their current value; gripper = open, close or an opening in
        [0, 1], applied after the motion; the target may be at most {max_move} m from the
        current position (otherwise it is rejected and the arm does not move); {move_rule}
{mobility}  finish reason="..."   end the episode

Arguments are key=value; numbers are plain (e.g. x=0.12). Quote strings with spaces.
"""

ORIENTATION_OBS = {
    "axes": """\
- ee_approach = unit vector along which the gripper points (from the wrist to the fingertips);
  [0, 0, -1] is straight down;
- ee_closing = unit vector along which the two fingers move when the gripper closes
  (perpendicular to ee_approach; the gripper looks the same with it reversed);""",
    "rpy": """\
- ee_rpy_deg = [roll, pitch, yaw] of the gripper in degrees (rotations about the fixed x, y, z
  axes, applied in that order); near pitch = +-90 roll and yaw are not unique, so they can
  jump there although the gripper did not turn;""",
    "quat": """\
- ee_quat_wxyz = the gripper orientation as a unit quaternion [w, x, y, z];""",
}
ORIENTATION_RULE = {
    "axes": """approach and closing are direction vectors as in ee_approach and ee_closing,
        written x,y,z (e.g. approach=0,0,-1 closing=1,0,0; they need not be normalised) or
        as down, up, +x, -x, +y, -y, +z, -z; they must be (nearly) perpendicular and are
        straightened to exactly perpendicular; given only approach, the closing direction
        turns with it as little as possible; closing and its reverse are the same grasp, and
        the gripper takes whichever needs less turning;""",
    "rpy": """roll, pitch, yaw in degrees as in ee_rpy_deg;""",
    "quat": """the orientation as a quaternion qw, qx, qy, qz (all four);""",
}

# Hands (PolicyIO.e2e_hand): `closing` is the platform's meaning of ee_closing, and a hand is
# not the same after a half turn about its approach axis.
ORIENTATION_OBS_HAND = """\
- ee_approach = unit vector along which the hand points (from the wrist to the fingertips);
  [0, 0, -1] is straight down;
- ee_closing = {closing} (perpendicular to ee_approach);"""
ORIENTATION_RULE_HAND = """approach and closing are direction vectors as in ee_approach and
        ee_closing, written x,y,z (e.g. approach=0,0,-1 closing=1,0,0; they need not be
        normalised) or as down, up, +x, -x, +y, -y, +z, -z; they must be (nearly)
        perpendicular and are straightened to exactly perpendicular; given only approach, the
        closing direction turns with it as little as possible; reversing closing turns the
        hand half around (the palm then faces the other way);"""

TIMED_MOVE_RULE = """the arm moves
        until it reaches the target or `duration` seconds pass (default and maximum
        {timeout}); the reply says how far it stopped from the target."""
IK_BLOCKED_TEXT = {
    "wrist_limit": (
        "the wrist roll joint reached its limit (it turns at most 180 degrees either way from "
        "its zero); the arm stopped. Turn the gripper the other way about its approach axis"
    ),
    "flip": (
        "the next pose on the straight line needs the arm to swing to a different joint "
        "configuration; the arm stopped instead of swinging. Try another gripper orientation "
        "or another way to the target"
    ),
}
GUARD_MOVE_RULE = """
        If going on would make the arm swing to a different joint configuration or spin the
        wrist past its limit, the arm stops and the reply says why (`blocked`)."""
RAMP_MOVE_RULE = """
        The gripper travels along the straight line to the target at most {speed} m/s and
        turns at most {turn} deg/s; that travel time is not counted against `duration`."""
REACH_MOVE_RULE = """the arm moves
        towards the target in up to {attempts} motion steps and stops once it is there; the
        reply says how far it stopped from the target, and `reach_limit` says when the
        straight line to the target leaves the arm's reach."""

MOBILITY_README = """\
  torso height=.. [duration=..]
        raise or lower the torso lift to an absolute height in [{low}, {high}] m; the arm, the
        frame of ee_position_m and the cameras mounted on the lift move with it, so
        ee_position_m stays the same while the gripper rises or sinks in the room.
  move_base [forward=..] [left=..] [turn=..] [duration=..]
        drive the wheeled base to a pose relative to where it stands now: forward and left in
        metres (at most {max_move} m per command) and a turn in degrees (counter-clockwise
        positive, at most {max_turn}), measured in the base's current heading; it drives and
        turns at the same time; the arm is held still relative to the base; the base stops when it
        arrives, after `duration` seconds (default and maximum {timeout}), or when something
        blocks it; the reply says how far it moved and why it stopped.
        Every reply's `base` gives the base pose relative to where the episode started
        (x forward, y left, yaw counter-clockwise) and the torso height; between commands the
        base and the torso stay where they are.
"""


# ---------------------------------------------------------------------- parsing


def parse_command(command: str | dict[str, Any]) -> tuple[str, dict[str, str]]:
    if isinstance(command, dict):
        name = str(command.get("command", "")).strip()
        args = {str(k): str(v) for k, v in (command.get("args") or {}).items()}
    else:
        try:
            parts = shlex.split(str(command))
        except ValueError as err:
            raise ValueError(f"cannot parse command: {err}") from None
        if not parts:
            raise ValueError("empty command; run `help`")
        name, args = parts[0], {}
        for part in parts[1:]:
            key, sep, value = part.partition("=")
            if not sep or not key:
                raise ValueError(f"arguments are key=value, got {part!r}")
            args[key] = value
    if name.startswith("./robot"):
        raise ValueError("send the command without './robot'")
    return name, args


def _parse_direction(value: str) -> np.ndarray:
    """'0,0,-1', '[0, 0, -1]' or a word such as 'down' -> unit vector."""
    text = value.strip().lower()
    if text in AXIS_WORDS:
        return np.asarray(AXIS_WORDS[text], dtype=np.float64)
    try:
        vector = np.array([float(v) for v in text.strip("[]() ").split(",")], dtype=np.float64)
    except ValueError:
        vector = np.zeros(0)
    if vector.shape != (3,) or not np.isfinite(vector).all() or np.linalg.norm(vector) < 1e-6:
        raise ValueError(
            f"direction {value!r} must be three numbers x,y,z (not all zero) or one of "
            f"{', '.join(AXIS_WORDS)}"
        )
    return vector / np.linalg.norm(vector)


def axes_to_mat(approach, closing) -> np.ndarray:
    """Rotation whose columns are approach, closing (made perpendicular) and their cross."""
    a = np.asarray(approach, dtype=np.float64)
    a = a / np.linalg.norm(a)
    c = np.asarray(closing, dtype=np.float64)
    c = c - a * float(a @ c)
    if np.linalg.norm(c) < 1e-6:
        raise ValueError("closing must not be parallel to approach")
    c = c / np.linalg.norm(c)
    return np.column_stack([a, c, np.cross(a, c)])


def _rotation_angle(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.arccos(np.clip((np.trace(a.T @ b) - 1) / 2, -1.0, 1.0)))


def _round(value: float, digits: int) -> float:
    rounded = round(float(value), digits)
    return 0.0 if rounded == 0 else rounded  # no "-0.0"


def _gripper_opening(value: str) -> float:
    if value == "open":
        return 1.0
    if value == "close":
        return 0.0
    opening = float(value)
    if not 0.0 <= opening <= 1.0:
        raise ValueError("gripper must be open, close or a number in [0, 1]")
    return opening


def _save_jpeg(path: Path, image: np.ndarray, quality: int) -> None:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(image, dtype=np.uint8)).save(path, quality=quality)


# ---------------------------------------------------------------------- rotations


def _rot2(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


def _wrap(angle: float) -> float:
    return float((angle + np.pi) % (2 * np.pi) - np.pi)


def _limit_vector(normalized: np.ndarray) -> np.ndarray:
    # Shrink, rather than clip per axis, so the command keeps its direction.
    peak = np.abs(normalized).max()
    return normalized / peak if peak > 1 else normalized


def _pose_error(target: np.ndarray, pose: np.ndarray) -> tuple[float, float]:
    position = float(np.linalg.norm(np.asarray(target[:3]) - np.asarray(pose[:3])))
    relative = quat_to_mat(target[3:]) @ quat_to_mat(pose[3:]).T
    angle = np.degrees(np.arccos(np.clip((np.trace(relative) - 1) / 2, -1.0, 1.0)))
    return position, float(angle)


def quat_to_mat(wxyz) -> np.ndarray:
    w, x, y, z = np.asarray(wxyz, dtype=np.float64) / np.linalg.norm(wxyz)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def mat_to_quat(matrix) -> np.ndarray:
    m = np.asarray(matrix, dtype=np.float64)
    trace = np.trace(m)
    if trace > 0:
        s = 2 * np.sqrt(trace + 1)
        q = [s / 4, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2 * np.sqrt(1 + m[0, 0] - m[1, 1] - m[2, 2])
        q = [(m[2, 1] - m[1, 2]) / s, s / 4, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = 2 * np.sqrt(1 + m[1, 1] - m[0, 0] - m[2, 2])
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, s / 4, (m[1, 2] + m[2, 1]) / s]
    else:
        s = 2 * np.sqrt(1 + m[2, 2] - m[0, 0] - m[1, 1])
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, s / 4]
    q = np.asarray(q)
    return q / np.linalg.norm(q) * (1 if q[0] >= 0 else -1)


def rpy_to_mat(rpy) -> np.ndarray:
    """Roll, pitch, yaw (rad) about the fixed x, y, z axes, applied in that order."""
    roll, pitch, yaw = rpy
    cr, sr, cp, sp, cy, sy = (
        np.cos(roll),
        np.sin(roll),
        np.cos(pitch),
        np.sin(pitch),
        np.cos(yaw),
        np.sin(yaw),
    )
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def mat_to_rpy(matrix) -> np.ndarray:
    m = np.asarray(matrix, dtype=np.float64)
    pitch = np.arcsin(np.clip(-m[2, 0], -1.0, 1.0))
    if abs(m[2, 0]) < 1 - 1e-9:
        roll = np.arctan2(m[2, 1], m[2, 2])
        yaw = np.arctan2(m[1, 0], m[0, 0])
    else:  # gimbal lock: fold yaw into roll
        roll = np.arctan2(-m[1, 2], m[1, 1])
        yaw = 0.0
    return np.array([roll, pitch, yaw])
