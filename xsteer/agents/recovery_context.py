"""Publish the observed Codex tool interaction from a reviewed, archived episode."""

import base64
import json
import re
import shutil
from pathlib import Path

from xsteer.agents.e2e_harness import parse_command


def _copy_observations(paths, workspace, history, end):
    for rel in paths:
        match = re.fullmatch(r"obs/s(\d+)_[\w-]+\.jpg", rel)
        if not match or int(match[1]) > end:
            raise ValueError(f"invalid public observation at step {end}: {rel}")
        src = (workspace / rel).resolve()
        if not src.is_relative_to(workspace.resolve()):
            raise ValueError("observation outside source workspace")
        dest = history / rel
        dest.parent.mkdir(exist_ok=True)
        shutil.copyfile(src, dest)


def public_context(
    session, source: Path, key: str, failure: int | None, reset: bool, with_history: bool
):
    """Recent unlabelled camera frames are written by the platform's exact-state replay."""
    if not reset and failure is None:
        raise ValueError("Continue requires an identified failure")
    if reset:
        common = "You start at the original initial state with a fresh interaction budget."
    else:
        common = (
            "The previous attempt encountered a local failure. You resume at that state with a "
            "fresh interaction budget. recent/ contains the two most recent camera observations "
            "in chronological order."
        )
    if not with_history:
        return common
    history = session.workspace / "history"
    history.mkdir()
    episode = source / "agent" / key
    shutil.copyfile(episode / "first_message.txt", history / "original_instruction.txt")
    commands = [
        json.loads(s) for s in (source / "commands" / f"{key}.jsonl").read_text().splitlines()
    ]
    initial, *actions = commands
    if initial["command"] != "start" or initial["step"] != 0:
        raise ValueError("missing original start observation")
    _copy_observations(initial["reply"]["images"].values(), episode / "workspace", history, 0)
    records = [{"step": 0, "start_observation": initial["reply"]}]
    action_index = 0
    step = 0
    for line in (episode / "codex_stream.jsonl").open():
        event = json.loads(line)
        if event["type"] != "item.completed":
            continue
        item = event["item"]
        if item["type"] == "agent_message":
            records.append({"step": step, "agent": item["text"]})
            continue
        if item["type"] != "mcp_tool_call":
            continue
        name, args = item["tool"], item["arguments"]
        row = {"start": step, "tool": name, "arguments": args}
        if name == "robot":
            command, params = parse_command(args["command"])
            if command not in ("status", "help"):
                expected = actions[action_index]
                if (command, params) != (expected["command"], expected["args"]):
                    raise ValueError(f"source command mismatch at {action_index + 1}")
                action_index += 1
                step = expected["step"]
                if not reset and step > failure:
                    row.update(end=failure, feedback="Command in progress at the cutoff.")
                    records.append(row)
                    break
        feedback = []
        for index, block in enumerate((item.get("result") or {}).get("content", [])):
            if block["type"] == "text":
                feedback.append(block["text"])
                if name == "robot":
                    try:
                        reply = json.loads(block["text"])
                    except ValueError:
                        continue
                    if isinstance(reply, dict):
                        _copy_observations(
                            (reply.get("images") or {}).values(),
                            episode / "workspace",
                            history,
                            step,
                        )
            elif block["type"] == "image":
                local = f"view_{len(records):04}_{index:02}.jpg"
                (history / local).write_bytes(base64.b64decode(block["data"], validate=True))
                feedback.append({"image": local})
            else:
                raise ValueError(f"unexpected public feedback type: {block['type']}")
        row.update(end=step, feedback=feedback, error=item.get("error"))
        records.append(row)
        if not reset and step == failure:
            break
    if reset:
        if action_index != len(actions):
            raise ValueError("incomplete full episode history")
        rubric = json.loads((source / "commands" / f"{key}.outcome.json").read_text())["rubric"]
        reviewed_outcome = {"previous_final_success": rubric["success_at_finish"]}
        if failure is not None:
            reviewed_outcome["reviewed_failure_step"] = failure
        records.append(reviewed_outcome)
    elif step < failure:
        raise ValueError("source ended before the reviewed failure boundary")
    (history / "interaction.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records))
    return common + (
        " history/interaction.jsonl contains the previous public interaction, in order. "
        "Image paths in that file are relative to history/. "
        "Use shell and view_images to inspect it."
    )
