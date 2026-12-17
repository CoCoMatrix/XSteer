"""Bind transient RGB caches to a private case snapshot before a disturbed Continue trial."""

import fcntl
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


def bind(case_path, session, workspace):
    case = Path(case_path).resolve()
    target = case.parent / ".branch_camera_cache"
    if target.is_relative_to(Path(workspace).resolve()):
        raise ValueError("Private camera snapshot cannot be in the Agent workspace")
    target.mkdir(exist_ok=True)
    identity = hashlib.sha256(case.read_bytes()).hexdigest()
    path = target / (identity + ".npz")
    env = session.adapter.env
    arrays = {}
    # Only camera observables are eligible. Clocks, derived features, controllers and
    # MuJoCo state are never substituted. Camera sets must match between branches.
    for name, observable in env._observables.items():
        if not name.endswith("_image"):
            continue
        for origin, frame in (
            ("observable", observable._current_observed_value),
            ("cache", env._obs_cache.get(name)),
            ("native", session._native.get(name) if isinstance(session._native, dict) else None),
        ):
            if frame is None:
                continue
            if (
                not isinstance(frame, np.ndarray)
                or frame.dtype != np.uint8
                or frame.ndim != 3
                or frame.shape[2] != 3
            ):
                raise ValueError("Unexpected RGB observable format: " + name)
            arrays[origin + "/" + name] = frame
    if not arrays:
        raise ValueError("No live camera caches at disturbed Continue boundary")
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not path.exists():
            with NamedTemporaryFile(dir=target, suffix=".npz", delete=False) as temp:
                np.savez_compressed(temp, **arrays)
            os.replace(temp.name, path)
        with np.load(path, allow_pickle=False) as frozen:
            if set(frozen.files) != set(arrays):
                raise ValueError("Different raw camera-cache sets at the branch")
            audit = {}
            # Validate all fields before writing any, including aliased buffers.
            for name, frame in arrays.items():
                ref = frozen[name]
                if (frame.shape, frame.dtype) != (ref.shape, ref.dtype):
                    raise ValueError("Different raw camera cache dimensions: " + name)
                delta = np.abs(frame.astype(np.int16) - ref.astype(np.int16))
                changed = np.any(delta, axis=2)
                if changed.mean() > 0.01 or delta.max() > 4 or delta.mean() > 0.01:
                    raise ValueError("Raw camera diverged from verified branch: " + name)
                audit[name] = dict(pixels=int(changed.sum()), max_value=int(delta.max()))
            for name, frame in arrays.items():
                if audit[name]["pixels"]:
                    np.copyto(frame, frozen[name])
    record = dict(
        case_sha256=identity,
        reference_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        fields=audit,
    )
    (Path(workspace).parent / "private_camera_cache_audit.json").write_text(
        json.dumps(record, indent=2)
    )
