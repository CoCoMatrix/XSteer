"""Reproduce an observed RoboCasa branch on the standard command harness."""

import copy
import hashlib
import json
import pickle
import tempfile
from pathlib import Path

import numpy as np

from xsteer.agents.e2e_replay import records_live_source_video

from .source_metrics import _hash, disturbance_state, recovery_metrics


class _BoundaryReached(Exception):
    """Interrupt a command whose observed failure occurred before it returned."""


class _PrefixVerifier:
    def __init__(self, steps, boundary, record_video):
        self.steps = steps
        self.boundary = boundary
        self.interrupt = False
        # The original capture mode determines whether motion disables cameras.
        self.video = True if record_video else None
        self.frames = []
        self.max_physical_error = 0.0
        self.max_action_error = 0.0

    def start(self, session):
        if self.boundary == 1:
            images = session._observation()["images"]
            self.frames.append({camera: image.copy() for camera, image in images.items()})

    def step(self, session, native, action):
        index = session.step - 1
        sim = session.adapter.env.sim
        physical = sim.get_state().flatten()
        expected = self.steps["physical"][index]
        actual_action = np.asarray(native, dtype=self.steps["native"].dtype)
        physical_error = float(np.max(np.abs(physical - expected)))
        action_error = float(np.max(np.abs(actual_action - self.steps["native"][index])))
        self.max_physical_error = max(self.max_physical_error, physical_error)
        self.max_action_error = max(self.max_action_error, action_error)
        if not (physical_error <= 1e-9 and action_error <= 1e-7):
            raise ValueError(
                f"source replay diverged at tick {session.step}: "
                f"physical={physical_error}, native_action={action_error}"
            )
        if session.step >= self.boundary - 1:
            if self.video is None:
                native_obs = session._native
                session.io.set_cameras(True)
                try:
                    session._native = session.io.refresh_observation()
                    images = session._observation()["images"]
                finally:
                    session._native = native_obs
                    session.io.set_cameras(False)
            else:
                images = session._observation()["images"]
            self.frames.append({key: img.copy() for key, img in images.items()})
        if self.interrupt and session.step == self.boundary:
            raise _BoundaryReached


def reproduce(session, directory, meta, steps, failure, mode, case_path=None):
    env = session.adapter.env
    branch = failure if mode == "Continue" else 0
    destination = session.workspace.parent / "reproduction.json"
    result = dict(available=False, mode=mode, branch_step=branch, failure_step=failure)
    try:
        with (directory / "ckpt_000000.pkl").open("rb") as stream:
            initial = pickle.load(stream)
        initial = initial["physical"] if isinstance(initial, dict) else initial
        initial_error = float(np.max(np.abs(env.sim.get_state().flatten() - initial)))
        result["initial_max_abs_error"] = initial_error
        if not initial_error <= 1e-9:
            raise ValueError(f"same-seed initial scene differs: {initial_error}")
        verifier = _PrefixVerifier(steps, branch, records_live_source_video(session.entry))
        if branch:
            # Separate bookkeeping, reports, and budgets, but the same live simulator.
            from xsteer.agents.e2e_harness import SessionRecord

            verifier.start(session)
            replay = copy.copy(session)
            replay.record = SessionRecord()
            replay.replay = verifier
            replay.log_path = None
            with tempfile.TemporaryDirectory(prefix="xsteer-branch-") as tmp:
                replay.workspace = Path(tmp)
                (replay.workspace / "obs").mkdir()
                for command in meta["commands"]:
                    if command["command"] == "start":
                        continue
                    if command["start"] != replay.step:
                        raise ValueError("source command boundary differs from replay")
                    verifier.interrupt = command["end"] > branch
                    try:
                        replay.handle(command)
                    except _BoundaryReached:
                        break
                    if replay.step != command["end"]:
                        raise ValueError("source command duration differs from replay")
                    if replay.step == branch:
                        break
            if replay.step != branch:
                raise ValueError(f"could only reproduce {replay.step} of {branch} steps")
            session._native = replay._native
            session._gripper_target = replay._gripper_target
            session._base_origin = replay._base_origin
            session._hold = replay._hold

        disturbance = session.adapter.disturbance
        if branch and "disturbance_sha256" in steps:
            expected_digest = bytes(steps["disturbance_sha256"][branch - 1]).decode("ascii")
            if _hash(disturbance_state(disturbance)) != expected_digest:
                raise ValueError("replayed disturbance differs from the recorded failure tick")
        data = env.sim.data
        state = env.sim.get_state().flatten()
        if branch:
            from xsteer.agents.e2e_harness import _save_jpeg

            if len(verifier.frames) != 2:
                raise ValueError("Continue requires exactly two pre-branch observations")
            recent = session.workspace / "recent"
            recent.mkdir()
            for index, images in enumerate(verifier.frames):
                if set(images) != set(session.io.embodiment.cameras):
                    raise ValueError("recent frame is missing a public camera")
                for camera, image in images.items():
                    _save_jpeg(
                        recent / f"frame_{index}_{camera}.jpg", image, session.config.image_quality
                    )

        if disturbance is not None and hasattr(disturbance, "snapshot"):
            if mode == "Continue" and case_path is not None:
                from .branch_camera_cache import bind

                bind(case_path, session, session.workspace)
            checkpoint = session.adapter.get_state()
            checkpoint["session_hold"] = copy.deepcopy(session._hold)
            checkpoint["base_origin"] = copy.deepcopy(session._base_origin)
            checkpoint["gripper_target"] = copy.deepcopy(session._gripper_target)
            checkpoint_file = session.workspace.parent / "branch_state.pkl"
            with checkpoint_file.open("wb") as stream:
                pickle.dump(checkpoint, stream, protocol=pickle.HIGHEST_PROTOCOL)
            result["saved_branch_checkpoint_sha256"] = hashlib.sha256(
                checkpoint_file.read_bytes()
            ).hexdigest()
            result["disturbance_version"] = disturbance.record["version"]
            if disturbance.before and "opening" in disturbance.before:
                result["disturbance_pre_opening"] = disturbance.before["opening"][
                    disturbance.target
                ]
        result.update(
            available=True,
            max_physical_error=verifier.max_physical_error,
            max_action_error=verifier.max_action_error,
            replayed_native_actions=branch,
            physics_sha256=_hash(state),
            controller_sha256=_hash(
                dict(
                    ctrl=data.ctrl,
                    warmstart=data.qacc_warmstart,
                    grip=session._gripper_target,
                    hold=session._hold,
                )
            ),
            rng_sha256=_hash(env.rng.bit_generator.state),
            disturbance_sha256=_hash(disturbance_state(disturbance)),
            trigger_step=getattr(disturbance, "trigger_step", None),
            remaining_pulse=getattr(disturbance, "remaining", None),
            simulator_tick=env.timestep,
            source_steps_sha256=hashlib.sha256((directory / "steps.npz").read_bytes()).hexdigest(),
            source_actions_sha256=hashlib.sha256(
                (directory.parents[1] / "commands" / f"{directory.name}.jsonl").read_bytes()
            ).hexdigest(),
            branch_metrics=public_scalars(recovery_metrics(session.adapter)),
        )
    except Exception as exc:
        result.update(available=False, error=str(exc))
        raise
    finally:
        destination.write_text(json.dumps(result, indent=2) + "\n")


def public_scalars(metrics):
    """JSON numeric/string representation of private scoring fields."""
    result = {}
    for key, value in metrics.items():
        scalar = (
            bytes(value).decode("utf-8")
            if isinstance(value, (bytes, np.bytes_))
            else np.asarray(value).tolist()
        )
        result[key] = None if isinstance(scalar, float) and not np.isfinite(scalar) else scalar
    return result
