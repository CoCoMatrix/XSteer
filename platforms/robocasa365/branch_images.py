"""Publish identical initial public images after independently verifying each recovery."""

import fcntl
import hashlib
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _paths(case_path, spec):
    override = spec.get("public_snapshot")
    if override is None and not spec.get("pair_id"):
        return None
    relative = (
        Path(override) if override is not None else Path(".public_snapshots") / case_path.stem
    )
    return (case_path.parent / relative).resolve()


def _compare(candidate, reference):
    if candidate == reference:
        return dict(changed_pixels=0, max_channel_error=0, mean_channel_error=0.0, accepted=True)
    from io import BytesIO

    live = np.array(Image.open(BytesIO(candidate)).convert("RGB"), dtype=np.int16)
    base = np.array(Image.open(BytesIO(reference)).convert("RGB"), dtype=np.int16)
    if live.shape != base.shape:
        raise ValueError("frozen and live image dimensions differ")
    delta = np.abs(live - base)
    changed = np.any(delta, axis=2)
    # Accept tiny rasterization / JPEG variations, fail closed on larger scene differences.
    return dict(
        changed_pixels=int(changed.sum()),
        max_channel_error=int(delta.max()),
        mean_channel_error=float(delta.mean()),
        accepted=bool(changed.mean() <= 0.01 and delta.max() <= 4 and delta.mean() <= 0.01),
    )


def bind(case_path, episode, *, workspace=None, publish_only=False):
    case_path = Path(case_path).resolve()
    spec = json.loads(case_path.read_text())
    target = _paths(case_path, spec)
    if target is None:
        return None
    episode = Path(episode)
    workspace = Path(workspace) if workspace is not None else episode / "workspace"
    if target.is_relative_to(workspace.resolve()):
        raise ValueError("private public-snapshot store is inside the model workspace")
    proof_path = episode / "reproduction.json"
    proof = json.loads(proof_path.read_text())
    mode = spec["mode"]
    boundary = spec["first_failure_step"] if mode == "Continue" else 0
    if not proof["available"] or (proof["mode"], proof["branch_step"], proof["failure_step"]) != (
        mode,
        boundary,
        spec["first_failure_step"],
    ):
        raise ValueError("public snapshot requires a matching, verified branch")
    key = f"{spec['task']}__{spec['seed']}"
    for name, field in (
        (f"commands/{key}.jsonl", "source_actions_sha256"),
        (f"replay/{key}/steps.npz", "source_steps_sha256"),
    ):
        frozen_source_hash = spec.get("source_sha256", {}).get(name)
        if frozen_source_hash is not None and frozen_source_hash != proof[field]:
            raise ValueError(f"public snapshot review and replay disagree on {name}")
    state_path = workspace / "obs/s00000_start_state.json"
    state = json.loads(state_path.read_text())
    cameras = ("agentview_center", "agentview_left", "agentview_right", "wrist")
    expected_images = {c: f"obs/s00000_start_{c}.jpg" for c in cameras}
    if state["images"] != expected_images:
        raise ValueError("unexpected RoboCasa public start camera set or paths")
    names = list(expected_images.values())
    if mode == "Continue":
        names.extend(f"recent/frame_{n}_{c}.jpg" for n in range(2) for c in cameras)
    evidence = {
        k: proof[k]
        for k in (
            "source_actions_sha256",
            "source_steps_sha256",
            "physics_sha256",
            "controller_sha256",
            "rng_sha256",
            "disturbance_sha256",
            "simulator_tick",
            "remaining_pulse",
        )
    }
    binding = dict(
        schema=1,
        pair=spec.get("pair_id"),
        task=spec["task"],
        seed=spec["seed"],
        mode=mode,
        branch_step=boundary,
        first_failure_step=spec["first_failure_step"],
        evidence=evidence,
        public_start_state_sha256=_digest(state_path.read_bytes()),
    )
    candidates = {name: (workspace / name).read_bytes() for name in names}
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if not target.exists():
            with TemporaryDirectory(dir=target.parent) as tmp:
                staging = Path(tmp) / "snapshot"
                staging.mkdir()
                hashes = {}
                for name, data in candidates.items():
                    dest = staging / name
                    dest.parent.mkdir(exist_ok=True)
                    dest.write_bytes(data)
                    hashes[name] = _digest(data)
                manifest = dict(binding=binding, images=hashes)
                (staging / "manifest.json").write_text(
                    json.dumps(manifest, indent=2, sort_keys=True) + "\n"
                )
                os.rename(staging, target)
        manifest_bytes = (target / "manifest.json").read_bytes()
        manifest = json.loads(manifest_bytes)
        if manifest["binding"] != binding or set(manifest["images"]) != set(names):
            raise ValueError(
                "public snapshot belongs to different source, physical state, or camera set"
            )
        accepted = True
        audit = {}
        for name, data in candidates.items():
            reference = (target / name).read_bytes()
            if _digest(reference) != manifest["images"][name]:
                raise ValueError(f"modified public snapshot image: {name}")
            diff = _compare(data, reference)
            audit[name] = dict(
                candidate_sha256=_digest(data), reference_sha256=_digest(reference), **diff
            )
            accepted &= diff["accepted"]
        if not publish_only:
            (episode / "public_render_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
        if not accepted:
            raise ValueError("public snapshot differs visually from independently restored scene")
        if not publish_only:
            for name in names:
                shutil.copyfile(target / name, workspace / name)
            proof["public_snapshot_manifest_sha256"] = _digest(manifest_bytes)
            proof_path.write_text(json.dumps(proof, indent=2) + "\n")
    return target / "obs"
