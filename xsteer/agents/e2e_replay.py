"""Replay data of end-to-end episodes: what every control step did, enough to watch, re-render or
re-run the episode afterwards (like the LEAF replay dataset).

A recorder attached to a RobotSession writes, outside the agent's workspace,
`<replay dir>/<entry>__<seed>/`:

- `meta.json`: entry, seed, platform, instruction, budgets, cameras, array layout, and the robot
  commands of the episode with the control step each one started at;
- `steps.npz`: one row per control step: the native action sent to the simulator, the standard
  `ee` target (per arm: ee_pose + gripper), the proprioception after the step (joint positions,
  ee_pose, measured gripper), the base pose and torso height on mobile robots, the robot command
  it belongs to, whether the task had succeeded by then and, on MuJoCo platforms, the full
  physical state after the step (`sim.get_state().flatten()`);
- `ckpt_<step>.pkl`: the platform's own snapshot (`adapter.get_state()`) at the start and every
  `checkpoint_every` steps, from which the native actions can be re-run on any platform.

`render_video` turns the recorded physical states into an mp4 (an agent view | the wrist view,
with the current robot command written above), without re-running physics; `rerun` re-executes
the native actions from the first snapshot and reports how far the final state is from the
recorded one.
"""

from __future__ import annotations

import json
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np

CHECKPOINT_EVERY = 100


def records_live_source_video(entry) -> bool:
    """Native RoboCasa sources render from recorded states, including in the Iterate suite."""
    return "replay:deferred" not in entry.factor_tags and any(
        tag.startswith("iterate:") for tag in entry.factor_tags
    )


def _sim(adapter: Any) -> Any | None:
    """The MuJoCo binding of robosuite-based platforms (RoboCasa365, LIBERO), or None."""
    sim = getattr(getattr(adapter, "env", None), "sim", None)
    return sim if sim is not None and hasattr(sim, "get_state") else None


class ReplayRecorder:
    def __init__(self, directory: Path, checkpoint_every: int = CHECKPOINT_EVERY):
        self.directory = Path(directory)
        self.checkpoint_every = checkpoint_every
        self.rows: dict[str, list[np.ndarray]] = {}
        self.meta: dict[str, Any] = {}
        self.closed = False
        self.video = None
        self.witness_log = None
        self.initial_physics_tick = None

    # ------------------------------------------------------------------ recording

    def start(self, session: Any) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        self.rc_clock = (
            float(session.adapter.env.sim.data.time)
            if session.adapter.name == "robocasa365"
            else None
        )
        self.rc_seconds = 0.0
        embodiment = session.io.embodiment
        self.meta = {
            "entry_id": session.entry.entry_id,
            "seed": session.seed,
            "platform": session.adapter.name,
            "instruction": session.instruction,
            "arms": session.arms,
            "cameras": list(embodiment.cameras),
            "control_hz": embodiment.control_hz,
            "max_steps": session.config.max_steps,
            "max_commands": session.config.max_commands,
            "orientation": session.config.orientation,
            "mobile": bool(getattr(session, "mobile", False)),
            "physical_state": _sim(session.adapter) is not None,
            "checkpoint_every": self.checkpoint_every,
            "started": time.time(),
        }
        self.meta.update(getattr(session, "recovery_protocol", {}))
        native_final = "eval:robotwin-native-final-v1" in session.entry.factor_tags
        if session.adapter.name == "robotwin" and (
            "iterate:changed" in session.entry.factor_tags or native_final
        ):
            self.initial_physics_tick = getattr(session.adapter.env, "history_physics_ticks", 0)
        initial_metrics = getattr(session.adapter, "recovery_start_metrics", None)
        if initial_metrics is not None:
            self.meta["initial_recovery_metrics"] = initial_metrics()
        if "history:pilot" in session.entry.factor_tags or native_final:
            self.meta["entry_definition"] = session.entry.model_dump(mode="json")
            self.witness_log = (self.directory / "witness.jsonl").open("w", buffering=1)
            self._witness(session)
        if getattr(session, "_recovery_note", None) or records_live_source_video(session.entry):
            from xsteer.interface.video import EpisodeVideo

            self.video = EpisodeVideo(
                self.directory / "rollout.mp4",
                fps=embodiment.control_hz or 25,
                grid=self.rc_clock is not None and len(embodiment.cameras) == 4,
            )
            self.video.add(session._observation())
        if session.adapter.name != "robotwin" or self.video is None:
            self._checkpoint(session, 0)

    def _witness(self, session):
        from platforms.robotwin.history_state import encode, witness

        self.witness_log.write(encode(witness(session.adapter.env)) + "\n")

    def step(self, session: Any, native: np.ndarray, action: dict[str, np.ndarray]) -> None:
        if self.witness_log is not None:
            self._witness(session)
        if self.rc_clock is not None:
            self.rc_seconds = float(session.adapter.env.sim.data.time) - self.rc_clock
        observation = session._observation()
        if self.video is not None:
            self.video.add(observation)
        state = observation["state"]
        row: dict[str, Any] = {
            "step": np.int32(session.step),
            "command": np.int32(session.commands_used),
            "ever_success": np.bool_(session.first_success_step is not None),
            "success": np.bool_(
                session.adapter.check_success(session.entry)["success"]
                if getattr(session.adapter, "uses_final_success", False)
                else session.first_success_step is not None
            ),
            "native": np.asarray(
                native, np.float64 if self.witness_log is not None else np.float32
            ),
            "target": np.concatenate(
                [
                    np.r_[action[session._key(a, "ee_pose")], action[session._key(a, "gripper")]]
                    for a in session.arms
                ]
            ).astype(np.float32),
            "ee_pose": np.concatenate(
                [np.asarray(state[session._key(a, "ee_pose")]) for a in session.arms]
            ).astype(np.float32),
            "gripper": np.array(
                [session._gripper_measured(a, state) for a in session.arms], np.float32
            ),
        }
        joints = [state.get(session._key(a, "joint_pos")) for a in session.arms]
        if all(j is not None for j in joints):
            row["joint_pos"] = np.concatenate([np.asarray(j) for j in joints]).astype(np.float32)
        if getattr(session, "mobile", False):
            now = session.io.mobility_state()
            row["base"] = np.r_[now["base_xy"], now["base_yaw"], now["torso_m"]].astype(np.float32)
        recovery_metrics = getattr(session.adapter, "recovery_metrics", None)
        if recovery_metrics is not None:
            row.update(recovery_metrics())
        sim = _sim(session.adapter)
        if sim is not None:
            row["physical"] = np.asarray(sim.get_state().flatten(), np.float64)
        # Optional ground-truth poses live only in the external replay, never in observations.
        private_poses = getattr(session.adapter, "replay_object_poses", None)
        if private_poses:
            for name, pose in private_poses().items():
                row[f"object_pose_{name}"] = np.asarray(pose, dtype=np.float32)
        contact_reader = getattr(session.adapter, "take_replay_contacts", None)
        if contact_reader:
            contacts = contact_reader()
            if contacts is not None:
                row["contact_pairs"] = contacts
        for key, value in row.items():
            self.rows.setdefault(key, []).append(value)
        if (
            self.checkpoint_every
            and session.step % self.checkpoint_every == 0
            and (session.adapter.name != "robotwin" or self.video is None)
        ):
            self._checkpoint(session, session.step)

    def _checkpoint(self, session: Any, step: int) -> None:
        try:
            state = session.adapter.get_state()
        except NotImplementedError:
            return
        with (self.directory / f"ckpt_{step:06d}.pkl").open("wb") as stream:
            pickle.dump(state, stream)

    def close(self, session: Any) -> None:
        """Write steps.npz and meta.json (idempotent)."""
        if self.closed:
            return
        self.closed = True
        if self.witness_log is not None:
            self.witness_log.close()
            if session.outcome and session.outcome.evaluation:
                from platforms.robotwin.history_state import encode, witness

                (self.directory / "terminal_witness.json").write_text(
                    encode(witness(session.adapter.env)) + "\n"
                )
        if self.video is not None:
            self.video.close()
        arrays = {key: np.stack(values) for key, values in self.rows.items()}
        np.savez_compressed(self.directory / "steps.npz", **arrays)
        # The command log stamps each command with the step it ended at; it started where the
        # previous one ended.
        commands, start = [], 0
        for c in session.record.commands:
            commands.append(
                {"start": start, "end": c["step"], "command": c["command"], "args": c["args"]}
            )
            start = c["step"]
        outcome = session.outcome
        if self.rc_clock is not None:
            self.meta["agent_simulation_s"] = self.rc_seconds
        if self.initial_physics_tick is not None:
            env = session.adapter.env
            ticks = getattr(env, "history_physics_ticks", 0) - self.initial_physics_tick
            self.meta.update(
                physics_ticks_including_validation=ticks,
                agent_simulation_s=(
                    ticks
                    - (
                        outcome.evaluation.get("terminal_validation_ticks", 0)
                        if outcome and outcome.evaluation
                        else 0
                    )
                )
                * float(env.scene.get_timestep()),
                physics_timestep_s=float(env.scene.get_timestep()),
            )
        self.meta.update(
            steps=int(session.step),
            commands=commands,
            finish_reason=session.record.finish_reason,
            success=bool(outcome.success) if outcome else None,
            **(
                {"first_success_step": session.first_success_step, **outcome.evaluation}
                if outcome
                else {"first_success_step": session.first_success_step}
            ),
            arrays={key: list(value.shape) for key, value in arrays.items()},
        )
        (self.directory / "meta.json").write_text(
            json.dumps(self.meta, indent=1, default=str), encoding="utf-8"
        )


# ---------------------------------------------------------------------- replay


def load(directory: Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    directory = Path(directory)
    meta = json.loads((directory / "meta.json").read_text())
    with np.load(directory / "steps.npz") as data:
        steps = {key: data[key] for key in data.files}
    return meta, steps


def command_text(meta: dict[str, Any], step: int) -> str:
    """The robot command running at `step` (the last one started at or before it)."""
    text = ""
    for c in meta.get("commands", []):
        if c["command"] in ("start", "status", "help") or c["end"] == c["start"]:
            continue  # no motion of its own
        if c["start"] >= step:
            break
        args = " ".join(f"{k}={v}" for k, v in (c.get("args") or {}).items())
        text = f"{c['command']} {args}".strip()
    return text


def _video_cameras(cameras: list[str]) -> list[str]:
    wrist = [c for c in cameras if "wrist" in c or "hand" in c]
    views = [c for c in cameras if c not in wrist]
    view = next((c for c in views if "center" in c), views[0] if views else None)
    return [c for c in (view, wrist[0] if wrist else None) if c]


def render_video(
    adapter: Any,
    io: Any,
    directory: Path,
    out: Path,
    every: int = 3,
    fps: int = 20,
) -> Path:
    """mp4 of the recorded episode from its physical states (MuJoCo platforms).

    The adapter must have been reset to the same (entry, seed); the episode's state is left
    at its last step. Played at fps / (control_hz / every) x real time (3x by default).
    """
    import imageio
    from PIL import Image, ImageDraw

    meta, steps = load(directory)
    sim = _sim(adapter)
    if sim is None or "physical" not in steps:
        raise ValueError("render_video needs recorded physical states on a MuJoCo platform")
    cameras = _video_cameras(meta["cameras"])
    toggle = getattr(io, "set_cameras", None)
    if callable(toggle):
        toggle(True)
    band = 54
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(out, fps=fps, quality=7, macro_block_size=8)
    title = f"{meta['entry_id']}  seed {meta['seed']}"
    instruction = str(meta.get("instruction") or "")
    try:
        indices = list(range(0, len(steps["step"]), every))
        if indices and indices[-1] != len(steps["step"]) - 1:
            indices.append(len(steps["step"]) - 1)
        for i in indices:
            sim.set_state_from_flattened(steps["physical"][i])
            sim.forward()
            images = io.standard_observation(io.refresh_observation())["images"]
            frame = np.concatenate([np.asarray(images[c], np.uint8) for c in cameras], axis=1)
            canvas = Image.new("RGB", (frame.shape[1], frame.shape[0] + band), (0, 0, 0))
            canvas.paste(Image.fromarray(frame), (0, band))
            draw = ImageDraw.Draw(canvas)
            step = int(steps["step"][i])
            done = " EVER SUCCESS" if bool(steps.get("ever_success", steps["success"])[i]) else ""
            draw.text((4, 2), title[:110], fill=(160, 160, 160))
            draw.text((4, 18), instruction[:110], fill=(255, 220, 120))
            status = f"step {step}{done}  {command_text(meta, step)}"
            draw.text((4, 34), status[:110], fill=(255, 255, 255))
            writer.append_data(np.asarray(canvas))
    finally:
        writer.close()
    return out


def rerun(adapter: Any, entry: Any, directory: Path) -> dict[str, Any]:
    """Re-execute the native actions from the first snapshot; compare with the recording.

    The adapter must have been reset to the same (entry, seed)."""
    meta, steps = load(directory)
    directory = Path(directory)
    with (directory / "ckpt_000000.pkl").open("rb") as stream:
        adapter.set_state(pickle.load(stream))
    report: dict[str, Any] = {"steps": int(len(steps["native"]))}
    sim = _sim(adapter)
    worst = 0.0
    for i, action in enumerate(steps["native"]):
        adapter.step(np.asarray(action, np.float64))
        if sim is not None and "physical" in steps:
            now = np.asarray(sim.get_state().flatten())
            worst = max(worst, float(np.abs(now - steps["physical"][i]).max()))
    if sim is not None and "physical" in steps:
        report["max_physical_deviation"] = worst
    report["success_at_end"] = bool(adapter.check_success(entry)["success"])
    report["success_recorded"] = meta.get("success")
    return report
