"""Evaluator-owned Iterate V4 memory. Only the returned projections are public."""

from __future__ import annotations

import base64
import json
import re
import shutil
from collections import deque
from copy import deepcopy
from dataclasses import dataclass

OPERATIONS = frozenset({"move_eef", "move_base", "torso"})
MODES = ("cross_attempt", "full", "short")


@dataclass(frozen=True)
class MemoryConfig:
    mode: str
    k: int | None = None
    refresh_interval: int | None = None

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError("unknown memory mode")
        if self.mode == "short":
            if self.refresh_interval is None:
                object.__setattr__(self, "refresh_interval", 1)
            elif type(self.refresh_interval) is not int or self.refresh_interval < 1:
                raise ValueError("refresh_interval must be a positive integer")
            if self.k is None:
                object.__setattr__(self, "k", 5)
            elif type(self.k) is not int or self.k < 1:
                raise ValueError("memory_k must be a positive integer")
        elif self.refresh_interval is not None:
            raise ValueError("refresh_interval applies only to short")
        elif self.k is not None:
            raise ValueError("memory_k applies only to short")

    @property
    def condition(self):
        return "with" if self.mode == "cross_attempt" else "without"

    def metadata(self, score=None):
        previous = self.mode == "cross_attempt"
        if previous != (type(score) is bool) or (not previous and score is not None):
            raise ValueError("score availability does not match memory mode")
        description = (
            "Read completed B calls in current/public_calls.jsonl with shell. "
            "Use view_images for original and returned images."
        )
        if previous:
            description += (
                " A is in history/: episode1.json, actions.jsonl, tools.jsonl, "
                "public_calls.jsonl, obs/ and frame_NNNNN.jpg. Use shell dd for byte ranges."
            )
        if self.mode == "short":
            description = (
                "Read current/window.json with shell; open its camera paths with view_images."
            )
        return dict(
            memory_mode=self.mode,
            memory_k=self.k,
            **({"refresh_interval": self.refresh_interval} if self.mode == "short" else {}),
            previous_history_available=previous,
            previous_outcome=("SUCCESS" if score else "FAILURE") if previous else None,
            history_access_description=description,
        )


def public_call(row):
    """Text and parameters already delivered to this client; never include private MCP state."""
    return {k: row[k] for k in ("name", "arguments", "output", "images", "is_error")}


def bind_memory(config, workspace, case_path, task, seed):
    """Before CLI launch, after the normal paired Reset. Private case never goes to the CLI."""
    case = json.loads(case_path.read_text())
    if (case["task"], case["seed"], case["protocol"]) != (task, seed, "reset_full_experience"):
        raise ValueError("expected the matching complete paired Reset")
    proof = json.loads((workspace.parent / "reproduction.json").read_text())
    witness = case.get("verified_witness_sha256")
    if not witness or proof.get("branch_witness_sha256", proof.get("witness_sha256")) != witness:
        raise ValueError("unverified B Reset witness")
    history = workspace / "history"
    if config.condition == "without":
        if history.exists() or (workspace / "recent").exists():
            raise ValueError("unexpected previous-attempt files")
        return config.metadata()
    key = f"{task}__{seed}"
    source = (case_path.resolve().parent / case["source"]).resolve()
    meta = json.loads((source / "replay" / key / "meta.json").read_text())
    summary = json.loads((history / "episode1.json").read_text())
    score = case["episode1_final_success"]
    if (
        type(score) is not bool
        or meta["final_success"] is not score
        or summary["environment_final_success"] is not score
        or (meta["entry_id"], meta["seed"]) != (task, seed)
        or (meta["instruction"], meta["steps"])
        != (summary["original_task_instruction"], summary["executed_motion_steps"])
    ):
        raise ValueError("previous episode identity, outcome or length mismatch")
    with (
        (source / "commands" / f"{key}.jsonl").open() as original,
        (history / "actions.jsonl").open() as actions,
    ):
        from itertools import zip_longest

        ending = None
        for line, copied in zip_longest(original, actions):
            if line is None or copied is None:
                raise ValueError("incomplete previous action sequence")
            row, visible = json.loads(line), json.loads(copied)
            ending = row
            reply = {k: v for k, v in row["reply"].items() if k != "images"}
            if (row["command"], row["args"], row["step"], reply) != (
                visible["command"],
                visible["args"],
                visible["end"],
                visible["feedback"],
            ):
                raise ValueError("previous action or feedback binding mismatch")
    if ending is None:
        raise ValueError("empty previous episode")
    declared = ending["command"] in {"finish", "give_up", "done"} and ending["reply"].get("ok")
    agent = source / "agent" / key
    runner_ended = json.loads((agent / "episode.json").read_text()).get("ended_by_runner")
    claim = ending["args"].get("reason") if declared and not runner_ended else None
    if claim == "tool-call budget used up (automatic)":
        claim = None
    if summary["agent_completion_statement"] != claim:
        raise ValueError("previous completion statement mismatch")
    if {p.name for p in history.glob("frame_*.jpg")} != {
        f"frame_{i:05}.jpg" for i in range(meta["steps"] + 1)
    }:
        raise ValueError("incomplete previous observation sequence")
    original = agent / "workspace" / "obs"
    dest = history / "obs"
    dest.mkdir()
    cameras = set(meta["cameras"])
    for path in original.iterdir():
        match = re.fullmatch(r"s\d+_[a-z0-9]+(?:_[a-z0-9]+)*\.jpg", path.name)
        if match and any(path.name.endswith("_" + camera + ".jpg") for camera in cameras):
            if path.is_symlink() or not path.is_file():
                raise ValueError("invalid original camera file")
            shutil.copyfile(path, dest / path.name)
    with (
        (agent / "mcp_transcript.jsonl").open() as log,
        (history / "public_calls.jsonl").open("x") as out,
    ):
        for line in log:
            row = json.loads(line)
            if row["ev"] == "tool":
                out.write(json.dumps(public_call(row), ensure_ascii=False) + "\n")
    summary["agent_final_message"] = None
    with (
        (agent / "codex_stream.jsonl").open() as stream,
        (history / "view_calls.jsonl").open("x") as views,
    ):
        for index, line in enumerate(stream):
            event = json.loads(line)
            if event.get("type") != "item.completed":
                continue
            item = event["item"]
            if item.get("type") == "agent_message":
                summary["agent_final_message"] = item["text"]
            if item.get("tool") == "view_images":
                blocks = (item.get("result") or {}).get("content", [])
                files = save_returned_images(history, index, blocks)
                views.write(
                    json.dumps(dict(arguments=item["arguments"], returned_images=files)) + "\n"
                )
    (history / "episode1.json").write_text(json.dumps(summary, ensure_ascii=False) + "\n")
    return config.metadata(score)


def save_returned_images(directory, call, blocks):
    paths = []
    for index, block in enumerate(blocks):
        if block["type"] == "image":
            ext = {"image/png": "png", "image/jpeg": "jpg"}[block["mimeType"]]
            rel = f"returned/{call}-{index}.{ext}"
            (directory / "returned").mkdir(exist_ok=True)
            (directory / rel).write_bytes(base64.b64decode(block["data"], validate=True))
            paths.append(rel)
    return paths


class OperationWindow:
    """One B attempt. Append only after a complete tool response, before the next decision.

    state/images are the latest public snapshot from the same robot. image values are
    original camera bytes (or immutable evaluator-owned handles), never agent file paths.
    Clock and step are monotone simulator counters, excluding terminal validation.
    """

    def __init__(self, config, instruction, initial_state, initial_images, *, step=0, seconds=0.0):
        self.config = config
        self.instruction = instruction
        self.groups = deque(maxlen=config.k)
        self.initial_queries = []
        self.state = deepcopy(initial_state)
        self.images = deepcopy(initial_images)
        self.step, self.seconds = step, seconds

    def complete(self, name, arguments, feedback, *, state, images, step, seconds):
        if step < self.step or seconds < self.seconds:
            raise ValueError("simulator counters moved backwards")
        operation = name == "robot" and operation_name(arguments.get("command"))
        event = deepcopy(dict(tool=name, arguments=arguments, feedback=feedback))
        if operation:
            if self.config.k and len(self.groups) == self.config.k:
                self.initial_queries.clear()
            self.groups.append(
                dict(
                    operation=event,
                    observations=deepcopy(images),
                    queries=[],
                    start_step=self.step,
                    end_step=step,
                    start_seconds=self.seconds,
                    end_seconds=seconds,
                )
            )
        else:
            queries = self.groups[-1]["queries"] if self.groups else self.initial_queries
            queries.append(event)
        self.state, self.images = deepcopy(state), deepcopy(images)
        self.step, self.seconds = step, seconds

    def projection(self, *, input_tokens=None):
        groups = list(self.groups)
        steps = sum(x["end_step"] - x["start_step"] for x in groups)
        seconds = sum(x["end_seconds"] - x["start_seconds"] for x in groups)
        return deepcopy(
            dict(
                instruction=self.instruction,
                current_state=self.state,
                latest_images=self.images,
                initial_queries=self.initial_queries,
                operations=groups,
                metrics=dict(
                    robot_commands=len(groups),
                    control_steps=steps,
                    sim_seconds=seconds,
                    input_tokens=input_tokens,
                ),
            )
        )


def operation_name(command):
    """Match the robot parser's quoted verb; count malformed attempts at a known verb too."""
    import shlex

    if not isinstance(command, str):
        return None
    try:
        parts = shlex.split(command)
    except ValueError:
        parts = command.split(maxsplit=1)
    return parts[0] if parts and parts[0] in OPERATIONS else None
