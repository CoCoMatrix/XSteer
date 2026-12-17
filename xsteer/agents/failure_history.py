"""Prepare one reviewed, prefix-bounded recovery trial on the normal robot server."""

import hashlib
import json
import re
from pathlib import Path

import numpy as np

from xsteer.agents.e2e_replay import load

RESET_TASKS = {"SlidingPush", "PullBoard"}
WINDOW = 2


def public_tool_records(source, key):
    """Only the robot interface and requests for original camera observations are transferable."""
    portable = source / "public_tools" / f"{key}.jsonl"
    if portable.is_file():
        return [json.loads(line) for line in portable.read_text().splitlines()]
    original = (source / "commands" / f"{key}.jsonl").resolve().parent.parent
    log = original / "agent" / key / "mcp_transcript.jsonl"
    if not log.exists():
        return []
    records = []
    step = 0
    for line in log.read_text().splitlines():
        row = json.loads(line)
        tool = row.get("name")
        if tool == "robot":
            raw = row.get("output") or []
            if not raw:
                continue
            try:
                reply = json.loads(raw[0])
            except (ValueError, TypeError):
                continue
            if not isinstance(reply, dict):
                continue
            images = reply.pop("images", {}) or {}
            ends = [
                int(m[1]) for path in images.values() if (m := re.match(r"obs/s(\d+)_", str(path)))
            ]
            end = max(step, max(ends, default=step + int(reply.get("control_steps", 0))))
            records.append(
                dict(
                    start=step,
                    end=end,
                    tool=tool,
                    command=row["arguments"]["command"],
                    feedback=reply,
                )
            )
            step = end
        elif tool == "view_images":
            frames = []
            for path in row.get("arguments", {}).get("paths", []):
                match = re.fullmatch(
                    r"obs/s(\d+)_\w+_(agentview_center|agentview_left|agentview_right|left_wrist|right_wrist|head|wrist)\.jpg",
                    path,
                )
                if match:
                    frames.append(dict(step=int(match[1]), camera=match[2]))
            if frames:
                records.append(dict(start=step, end=step, tool=tool, frames=frames))
    return records


def _public_files(
    session, source, key, failure, reset, with_history, full_experience=False, include_tools=False
):
    import cv2

    history = session.workspace / "history"
    window = session.workspace / "recent"
    if with_history:
        history.mkdir()
    if not reset:
        window.mkdir()
    cap = cv2.VideoCapture(str(source / "videos" / f"{key}.mp4"))
    if (with_history or not reset) and not cap.isOpened():
        raise ValueError("missing original camera observations")
    try:
        for step in range(failure + 1) if with_history or not reset else ():
            ok, rgb = cap.read()
            if not ok:
                raise ValueError(f"missing original observation at {step}")
            if with_history and not cv2.imwrite(str(history / f"frame_{step:05}.jpg"), rgb):
                raise OSError("history image write failed")
            if not reset and step > failure - WINDOW:
                index = step - max(0, failure - WINDOW + 1)
                if not cv2.imwrite(str(window / f"frame_{index}.jpg"), rgb):
                    raise OSError("recent image write failed")
    finally:
        cap.release()
    if with_history:
        log = source / "commands" / f"{key}.jsonl"
        records = []
        last = 0
        for line in log.read_text().splitlines():
            row = json.loads(line)
            end = row["step"]
            if last >= failure and not full_experience:
                break
            record = {
                "start": last,
                "end": min(end, failure),
                "command": row["command"],
                "args": row["args"],
            }
            if end <= failure:
                reply = dict(row["reply"])
                # The canonical time-indexed frame contains all three camera views.
                reply.pop("images", None)
                record["feedback"] = reply
            else:
                record["feedback"] = "Command in progress at the end of the recording."
            records.append(record)
            last = end
        (history / "actions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    if with_history and (include_tools or full_experience):
        visible = []
        for record in public_tool_records(source, key):
            if not full_experience and record["end"] >= failure:
                break
            visible.append(record)
        if visible:
            (history / "tools.jsonl").write_text("".join(json.dumps(r) + "\n" for r in visible))
    if full_experience:
        note = "You are starting a new task episode with a fresh interaction budget."
        if with_history:
            note += (
                f" Prior observations through frame_{failure:05}.jpg are in history/. "
                "history/actions.jsonl contains the full indexed actions and public feedback. "
                "Recorded robot and camera queries, when available, are in history/tools.jsonl."
            )
        return note
    note = "\nAn earlier attempt encountered a failure. You have a fresh interaction budget. "
    if reset:
        note += "You are at the initial scene of the same instance. "
    else:
        note += (
            "You are at the failure state. recent/frame_0.jpg and recent/frame_1.jpg "
            "show the last two observations, oldest first. "
        )
    if with_history:
        note += (
            "Prior camera observations are in history/frame_00000.jpg through "
            f"history/frame_{failure:05}.jpg. history/actions.jsonl contains indexed actions "
            "and available feedback, ending at the failure. "
            "Use shell to read it and view_images to inspect selected frames. "
        )
    return note.strip()


def _state_matches(actual, expected):
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(
            _state_matches(actual[k], v) for k, v in expected.items()
        )
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(
            _state_matches(a, b) for a, b in zip(actual, expected, strict=True)
        )
    if isinstance(expected, float):
        return bool(np.isclose(actual, expected, rtol=0, atol=1e-5))
    return actual == expected


# Position bounds in metres; each is below the clearance relevant to its task.
# Keep contacts, latches, controller drives, EEF state and velocities under the
# existing deterministic witness checks. An object position alone never qualifies.
POSITION_TOLERANCE = {
    "RT-E1": 0.00005,
    "RT-E-G": 0.000025,
    "RT-E2": 0.0001,
    "RT-E3": 0.0001,
    "RT-E9": 0.00005,
    "RT-E-B": 0.0001,
    "RT-E-J": 0.0001,
    "RT-P2": 0.0002,
    "RT-P4": 0.0001,
    "RT-P5": 0.0001,
    "RT-P6": 0.00005,
    "RT-P7": 0.0001,
    "RT-P-A": 0.0001,
    "RT-P-G": 0.0001,
    "RT-P-I": 0.0001,
    "RT-P-M": 0.0001,
}


def witness_checks(actual, expected, task):
    if actual.keys() != expected.keys():
        return {"schema": False}
    checks = {key: _state_matches(actual[key], value) for key, value in expected.items()}
    if task in POSITION_TOLERANCE:
        poses = actual["poses"]
        checks["poses"] = poses.keys() == expected["poses"].keys() and all(
            np.linalg.norm(np.subtract(poses[name][:3], pose[:3])) <= POSITION_TOLERANCE[task]
            and _state_matches(poses[name][3:], pose[3:])
            for name, pose in expected["poses"].items()
        )
    return checks


def reset_layout_seed(entry_id, seed, attempt=0):
    key = f"robotwin/full-experience/v1/{entry_id}/{seed}".encode()
    if attempt:
        if not 0 < attempt < 128:
            raise ValueError("layout attempt outside registered candidate sequence")
        key += f"/{attempt}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "big")


def prepare(session, spec_path, condition):
    try:
        return _prepare(session, spec_path, condition)
    except (ValueError, KeyError, IndexError, OSError) as error:
        proof_path = session.workspace.parent / "reproduction.json"
        proof = json.loads(proof_path.read_text()) if proof_path.exists() else {}
        proof.update(available=False, status="REPLAY_FAILED", reason=str(error))
        proof_path.write_text(json.dumps(proof, indent=2))
        raise


def _prepare(session, spec_path, condition):
    spec = json.loads(Path(spec_path).read_text())
    if "entry_definition" in spec and spec["entry_definition"] != session.entry.model_dump(
        mode="json"
    ):
        raise ValueError("paired launch does not match the verified suite entry")
    source = (Path(spec_path).resolve().parent / spec["source"]).resolve()
    key = f"{session.entry.entry_id}__{session.seed}"
    if (session.entry.entry_id, session.seed) != (spec["task"], spec["seed"]):
        raise ValueError("case does not match this task and seed")
    directory = source / "replay" / key
    meta, steps = load(directory)
    protocol = spec.get("protocol", "legacy")
    if session.adapter.name == "robocasa365":
        valid_protocols = ("legacy", "robocasa-nd-round3-v1")
    else:
        valid_protocols = ("legacy", "continue", "reset_full_experience")
    if protocol not in valid_protocols:
        raise ValueError("unknown recovery protocol")
    full = protocol == "reset_full_experience"
    if full and (meta.get("archive_scope") == "prefix" or meta.get("success") is None):
        raise ValueError("Full Experience requires the complete original Natural episode")
    failure = meta["steps"] if full else spec["first_failure_step"]
    if failure is None:
        if session.adapter.name != "robocasa365" or spec.get("mode") != "Reset":
            raise ValueError("Continue requires an identified failure")
    elif not full and (type(failure) is not int or not 1 <= failure <= meta["steps"]):
        raise ValueError("failure step is outside the recorded trajectory")
    if (meta["max_commands"], meta["max_steps"], meta["instruction"]) != (
        session.config.max_commands,
        session.config.max_steps,
        session.instruction,
    ):
        raise ValueError("source instruction or budgets differ")
    if session.adapter.name == "robocasa365":
        from platforms.robocasa365.history_state import reproduce

        mode = spec["mode"]
        if mode not in {"Continue", "Reset"}:
            raise ValueError(f"Unsupported RoboCasa recovery mode {mode!r}")
        reproduce(
            session,
            directory,
            meta,
            steps,
            failure,
            mode,
            spec_path if spec.get("pair_id") else None,
        )
        from xsteer.agents.recovery_context import public_context

        return public_context(session, source, key, failure, mode == "Reset", condition == "with")

    from platforms.robotwin.history_state import encode, witness

    reset = full or (protocol == "legacy" and session.entry.task in RESET_TASKS)
    branch_step = 0 if reset else failure
    proofs = directory / "witness.jsonl"
    proof_path = session.workspace.parent / "reproduction.json"
    if not proofs.exists():
        proof_path.write_text(
            json.dumps(
                {
                    "available": False,
                    "reason": "source lacks physical witness for replay verification",
                }
            )
        )
        raise ValueError("source has no physics witness")
    expected = json.loads(proofs.read_text().splitlines()[branch_step])
    if full:
        # First verify the Natural origin, then build the paired, preassigned layout.
        origin = json.loads(encode(witness(session.adapter.env)))
        if not _state_matches(origin, expected):
            raise ValueError("Natural initial witness differs")
        layout_seed = reset_layout_seed(
            session.entry.entry_id, session.seed, spec.get("layout_attempt", 0)
        )
        if spec["layout_seed"] != layout_seed:
            raise ValueError("Reset layout seed differs from its preregistered derivation")
        layout_entry = session.entry.model_copy(
            update={"task_kwargs": {**session.entry.task_kwargs, "layout_seed": layout_seed}}
        )
        session._native = session.adapter.reset(layout_entry, session.seed)
        session._apply_task_budget()
        # A paired dry run records the new initial witness before any model execution.
        expected = spec["reset_witness"]

    if branch_step:
        if len(steps["native"]) < branch_step:
            raise ValueError("recorded native actions end before the failure")
        for action in steps["native"][:branch_step]:
            with session.io.continue_after_success():
                session._native = session.adapter.step(action)
        session.io.set_step_limit(branch_step + session.config.max_steps)
    actual = json.loads(encode(witness(session.adapter.env)))
    checks = witness_checks(actual, expected, key.split("__")[0])
    digest = hashlib.sha256(encode(actual).encode()).hexdigest()
    if "verified_witness_sha256" in spec:
        checks["verified_origin"] = digest == spec["verified_witness_sha256"]
    proof = {
        "available": all(checks.values()),
        "status": "VERIFIED" if all(checks.values()) else "REPLAY_FAILED",
        "branch_step": branch_step,
        "failure_step": failure,
        "mode": "ResetFullExperience" if full else ("Reset" if reset else "Continue"),
        "checks": checks,
        "witness_sha256": digest,
    }
    proof_path.write_text(json.dumps(proof, indent=2))
    if not proof["available"]:
        raise ValueError(f"failed to reproduce {key} at {branch_step}: {checks}")
    session.recovery_protocol = {
        "protocol": protocol,
        "history_condition": condition,
        "source_entry": key,
        "branch_step": branch_step,
        "branch_witness_sha256": proof["witness_sha256"],
    }
    if full:
        session.recovery_protocol["layout_seed"] = layout_seed
    note = _public_files(
        session, source, key, failure, reset, condition == "with", full, protocol != "legacy"
    )
    if full and condition == "with" and "episode1_final_success" in spec:
        return final_note(session, spec, source, key, meta, note)
    return note


def final_note(session, spec, source, key, meta, note):
    # A historical episode can have a frozen rescore newer than its raw metadata.
    score = spec["episode1_final_success"]
    end = json.loads((source / "commands" / f"{key}.jsonl").read_text().splitlines()[-1])
    reply = end["reply"]
    declared = end["command"] in ("finish", "done", "give_up") and reply.get("episode_over")
    automatic = (reply.get("episode_ended") or {}).get("episode_over", False)
    if (
        type(score) is not bool
        or end["step"] != meta["steps"]
        or not ((declared and reply.get("ok")) or automatic)
    ):
        raise ValueError("unverified Episode 1 score or ending")
    agent_record = source / "agent" / key / "episode.json"
    runner_closed = agent_record.exists() and json.loads(agent_record.read_text()).get(
        "ended_by_runner"
    )
    claim = end["args"].get("reason") if declared and not runner_closed else None
    if claim == "tool-call budget used up (automatic)":
        claim = None
    summary = {
        "original_task_instruction": meta["instruction"],
        "environment_final_success": score,
        "executed_motion_steps": meta["steps"],
        "normal_termination": not bool(runner_closed),
        "agent_completion_statement": claim,
    }
    public = json.dumps(summary, ensure_ascii=False)
    (session.workspace / "history" / "episode1.json").write_text(public + "\n")
    note += (
        "\nEpisode 1 record (also in history/episode1.json). "
        "environment_final_success is the environment's final score. "
        "agent_completion_statement is the previous agent's own assessment.\n" + public
    )
    return note
