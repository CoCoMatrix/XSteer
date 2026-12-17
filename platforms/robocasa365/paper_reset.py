"""Private, independently verified paired Reset for the V3 E/P evaluation."""

import json
from pathlib import Path

from .adapter import native_iterate_entry
from .execution_v2_layout import digest


def prepare_entry(session, path):
    spec = json.loads(Path(path).read_text())
    assert spec["task"] == session.entry.entry_id and spec["seed"] == session.seed
    key = "native_layout_seed" if native_iterate_entry(session.entry) else "layout_seed"
    return session.entry.model_copy(
        update={"task_kwargs": {**session.entry.task_kwargs, key: spec["layout_seed"]}}
    )


def experience(session, path, condition):
    from xsteer.agents.failure_history import _public_files, final_note

    spec = json.loads(Path(path).read_text())
    key = f"{session.entry.entry_id}__{session.seed}"
    source = Path(spec["source"])
    meta = json.loads((source / "replay" / key / "meta.json").read_text())
    assert (
        meta["entry_id"],
        meta["seed"],
        meta["instruction"],
        meta["max_steps"],
        meta["max_commands"],
    ) == (
        session.entry.entry_id,
        session.seed,
        session.instruction,
        session.config.max_steps,
        session.config.max_commands,
    )
    assert meta["final_success"] is spec["episode1_final_success"]
    state = session.adapter.get_state()
    witness = digest(state)
    if native_iterate_entry(session.entry):
        label = state["parameters"]["native_identity"]
    else:
        label = state["parameters"].get("planning_condition", state["parameters"].get("level"))
    assert label is not None and label == spec["condition"]
    assert digest(state["integration"]) != spec["natural_integration"]
    if "verified_witness_sha256" in spec and witness != spec["verified_witness_sha256"]:
        raise ValueError("paired private initial state mismatch")
    session.recovery_protocol = dict(
        protocol="reset_full_experience",
        source_entry=key,
        branch_step=0,
        history_condition=condition,
        branch_witness_sha256=witness,
        layout_seed=spec["layout_seed"],
    )
    (session.workspace.parent / "reproduction.json").write_text(
        json.dumps(session.recovery_protocol)
    )
    note = _public_files(session, source, key, meta["steps"], True, condition == "with", True, True)
    return final_note(session, spec, source, key, meta, note) if condition == "with" else note


def align_start(workspace, frozen):
    """Check all current views against the frozen capture before publishing exact bytes."""
    from .branch_images import _compare

    folder = workspace / "obs"
    current = sorted(folder.glob("s00000_start_*.jpg"))
    if len(current) != 4 or {p.name for p in current} != {p.name for p in frozen.glob("*.jpg")}:
        raise ValueError("incomplete four-camera start")
    evidence = {}
    for path in current:
        ref = (frozen / path.name).read_bytes()
        result = _compare(path.read_bytes(), ref)
        if not result["accepted"]:
            raise ValueError(f"camera difference exceeds renderer tolerance: {path.name} {result}")
        evidence[path.name] = result
        path.write_bytes(ref)
    return evidence
