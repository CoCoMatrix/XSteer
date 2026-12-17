"""Private source evidence collected alongside a standard single-policy rollout."""

import fcntl
import gzip
import hashlib
import json
import tempfile
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from xsteer.interface.video import EpisodeVideo


@contextmanager
def episode_lease(endpoint):
    """One complete episode per shared local policy server, including reset."""
    if endpoint is None:
        yield
        return
    key = hashlib.sha256(endpoint.encode()).hexdigest()
    with (Path(tempfile.gettempdir()) / f"xsteer-policy-{key}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _json(value):
    if isinstance(value, (bytes, np.bytes_)):
        return value.decode()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


class SourceReplay:
    """Steps start at one. The reset has a separate physical state and video frame."""

    def __init__(self, directory):
        self.directory = Path(directory)
        self.rows = defaultdict(list)
        self.meta = {}
        self.first_success = None
        self.video = None
        self.wrenches = []
        self.native_step = None

    def start(self, adapter, entry, seed, io, config, obs):
        self.directory.mkdir(parents=True, exist_ok=True)
        marker = self.directory / "meta.json"
        marker.unlink(missing_ok=True)
        env = adapter.env
        sim = env.sim
        initial = adapter.recovery_metrics()
        if "native_success_now" not in initial:
            raise ValueError(f"no source replay metrics registered for {entry.task}")
        self.first_success = 0 if initial["native_success_now"] else None
        self.meta = dict(
            format="xsteer-policy-source/1",
            entry_id=entry.entry_id,
            seed=seed,
            task=entry.task,
            factor_tags=entry.factor_tags,
            platform=adapter.name,
            instruction=obs["instruction"],
            max_steps=config.max_steps,
            stop_on_success=config.stop_on_success,
            cameras=list(obs["images"]),
            control_hz=io.embodiment.control_hz,
            initial_recovery_metrics={
                k: None if k == "disturbance_pre_opening" and np.isnan(v) else v
                for k, v in initial.items()
            },
            scene=env.get_ep_meta(),
            nq=sim.model.nq,
            nv=sim.model.nv,
            physical_layout=["time", "qpos", "qvel"],
            native_action="validated policy command passed to adapter.step",
            applied_native_action="command passed to env.step after any intervention",
            video_layout="2x2, row-major in camera order; reset frame then one per tick",
        )
        with gzip.open(self.directory / "scene.xml.gz", "wt", encoding="utf-8") as xml:
            xml.write(sim.model.get_xml())
        np.savez_compressed(
            self.directory / "initial.npz", physical=sim.get_state().flatten(), **obs["state"]
        )
        self.video = EpisodeVideo(
            self.directory / "rollout.mp4", fps=io.embodiment.control_hz, grid=True
        )
        self.video.add(obs)
        # D2's cabinet release changes the gripper inside the frozen intervention.
        # Observe the actual env command and wrenches at that last public step boundary.
        self.env = env
        self.native_step = env.step

        def record_applied(action, *args, **kwargs):
            self.applied = np.asarray(action, dtype=np.float64).copy()
            if adapter.disturbance is not None:
                row = {}
                for name in ("qfrc_applied", "xfrc_applied"):
                    forces = np.asarray(getattr(sim.data, name))
                    indices = np.argwhere(forces != 0)
                    if indices.size:
                        row[name] = [
                            [*index.tolist(), float(forces[tuple(index)])] for index in indices
                        ]
                if row:
                    self.wrenches.append({"step": int(env.timestep) + 1, **row})
            return self.native_step(action, *args, **kwargs)

        env.step = record_applied

    def step(self, adapter, obs, native, action, chunk_start):
        step = int(obs["step"])
        metrics = adapter.recovery_metrics()
        if metrics["native_success_now"] and self.first_success is None:
            self.first_success = step
        row = dict(
            step=np.int32(step),
            physical=adapter.env.sim.get_state().flatten(),
            native=native,
            applied_native=self.applied,
            policy_chunk_start=bool(chunk_start),
            success=self.first_success is not None,
            **obs["state"],
            **metrics,
        )
        row.update({f"action_{key}": value for key, value in action.items()})
        for key, value in row.items():
            self.rows[key].append(np.array(value, copy=True))
        self.video.add(obs)

    def close(self):
        if self.native_step is not None:
            self.env.step = self.native_step
            self.native_step = None
        if self.video is not None:
            self.video.close()
            self.video = None

    def finish(self, outcome):
        arrays = {k: np.stack(v) for k, v in self.rows.items()}
        if (
            outcome.steps < 1
            or not np.array_equal(arrays["step"], np.arange(1, outcome.steps + 1))
            or any(len(v) != outcome.steps for v in arrays.values())
            or bool(arrays["native_success_now"][-1]) != outcome.success
        ):
            raise ValueError(
                "policy source replay is incomplete or disagrees with the terminal judge"
            )
        np.savez_compressed(self.directory / "steps.npz", **arrays)
        (self.directory / "wrenches.json").write_text(json.dumps(self.wrenches) + "\n")
        self.meta.update(
            steps=outcome.steps,
            arrays={k: list(v.shape) for k, v in arrays.items()},
            first_success_step=self.first_success,
            ever_native_success=self.first_success is not None,
            native_success_at_finish=outcome.success,
            success=outcome.success,
            finish_reason="native_success" if outcome.success else "step_limit",
        )
        temporary = self.directory / "meta.json.tmp"
        temporary.write_text(json.dumps(self.meta, default=_json, allow_nan=False, indent=1) + "\n")
        temporary.replace(self.directory / "meta.json")


def validate(output, entry_id, seed, *, video_frames=True):
    """Validate one completed source, including agreement with its standard result."""
    output = Path(output)
    key = f"{entry_id}__{seed}"
    replay = output / "replay" / key
    meta = json.loads((replay / "meta.json").read_text())
    rubric = json.loads((output / "rubric" / f"{key}.json").read_text())
    rows = [json.loads(line) for line in (output / "results.jsonl").read_text().splitlines()]
    matches = [r for r in rows if r["entry_id"] == entry_id and r["seed"] == seed]
    steps = meta["steps"]

    def require(condition, label):
        if not condition:
            raise ValueError(f"{key}: inconsistent or missing {label}")

    require(meta.get("format") == "xsteer-policy-source/1", "schema")
    require(meta["entry_id"] == entry_id and meta["seed"] == seed, "identity")
    require(len(matches) == 1 and matches[0]["success"] == rubric["success"], "result")
    require(steps == rubric["steps"] and steps > 0, "steps")
    require(steps == meta["max_steps"] or rubric["success"], "stop condition")
    require(meta["cameras"] == ["center", "wrist", "left", "right"], "video views")
    with gzip.open(replay / "scene.xml.gz", "rb") as scene:
        require(b"<mujoco" in scene.read(), "scene XML")
    initial = meta["initial_recovery_metrics"]
    with np.load(replay / "steps.npz", allow_pickle=False) as data:
        required = {
            "step",
            "success",
            "native_success_now",
            "simulator_tick",
            "physical",
            "native",
            "applied_native",
            "policy_chunk_start",
            "ee_pose",
            "joint_pos",
            "base_pose",
            "gripper",
            "gripper_qpos",
            "action_delta_pose",
            "action_gripper",
            "action_base_mode",
            "action_base_motion",
        }
        required.update(initial)
        require(required <= set(data.files), "step fields")
        for name in data.files:
            values = data[name]
            require(len(values) == steps and list(values.shape) == meta["arrays"][name], name)
            if name == "disturbance_pre_opening":
                require(np.array_equal(np.isnan(values), data["perturbation_tick"] == 0), name)
                require(not np.isinf(values).any(), name)
            elif np.issubdtype(values.dtype, np.number):
                require(np.isfinite(values).all(), name)
        ticks = np.arange(1, steps + 1)
        require(np.array_equal(data["step"], ticks), "step order")
        require(
            np.array_equal(data["simulator_tick"], initial["simulator_tick"] + ticks),
            "simulator clock",
        )
        with np.load(replay / "initial.npz", allow_pickle=False) as reset:
            width = 1 + meta["nq"] + meta["nv"]
            require(
                data["physical"].shape == (steps, width) and reset["physical"].shape == (width,),
                "physical state",
            )
            require(
                np.allclose(
                    data["physical"][:, 0],
                    reset["physical"][0] + ticks / meta["control_hz"],
                    rtol=0,
                    atol=1e-7,
                ),
                "elapsed simulation time",
            )
        now = data["native_success_now"]
        ever = np.logical_or.accumulate(np.r_[initial["native_success_now"], now])
        first = int(np.flatnonzero(ever)[0]) if ever.any() else None
        require(np.array_equal(data["success"], ever[1:]), "ever-success series")
        require(
            meta["first_success_step"] == first and meta["ever_native_success"] == bool(ever[-1]),
            "first/ever success",
        )
        require(
            meta["native_success_at_finish"] == rubric["success"] == bool(now[-1]),
            "terminal success",
        )
        require(
            data["native"].shape == data["applied_native"].shape == (steps, 12), "applied action"
        )
        disturbance = "iterate:D" in meta["factor_tags"]
        if disturbance:
            require("disturbance:rc-nd-v2" in meta["factor_tags"], "frozen disturbance")
            require("perturbation_triggered" in rubric["rubric"], "D2 audit")
            require("perturbation_tick" in data.files, "D2 source series")
        else:
            require(
                "perturbation_tick" not in data.files and not rubric["rubric"],
                "untouched native task",
            )
            require(np.array_equal(data["native"], data["applied_native"]), "natural action")
    forces = json.loads((replay / "wrenches.json").read_text())
    require(all(1 <= item["step"] <= steps for item in forces), "force ticks")
    video = replay / "rollout.mp4"
    require(video.stat().st_size > 0, "observation video")
    if video_frames:
        import imageio_ffmpeg

        frames, _ = imageio_ffmpeg.count_frames_and_secs(str(video))
        require(frames == steps + 1, "observation frame count")
    return {
        "entry_id": entry_id,
        "seed": seed,
        "steps": steps,
        "first_success_step": first,
        "native_success_at_finish": bool(now[-1]),
        "video_frames": steps + 1 if video_frames else None,
    }
