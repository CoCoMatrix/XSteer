"""Evaluate one system on one platform suite and write EpisodeResult JSON lines.

S1 (and the optional S2) is a policy server (--s1 HOST:PORT, see scripts/serve_policy.py)
or a policy loaded into this process (--s1-policy NAME), which needs the policy's
dependencies in the simulator environment. Results go to $XSTEER_OUTPUT/runs/<run_id>/:
results.jsonl, errors.jsonl, rubric/ and commands/<entry>__<seed>.json, config.json and
invocations.jsonl. Goal images S2 sent as bytes are saved as commands/<entry>__<seed>/
<step>_goal.<png|jpg> and named in their command's reference.goal_image_file.

A release track (``--suite instruct``, ``standard``, ``imitate``, ...) carries the formal
evaluation: only its entries with ``eval_seeds`` run, on those seeds, each with its own
``max_steps`` unless --max-steps is given (docs/evaluation.md). The dev suite runs every entry
on its ``seeds``.

Rerunning the same run_id skips (entry, seed) pairs that already have a result, and refuses
to continue when the models, the suite or the limits differ from the recorded ones. An
episode that raises is written to errors.jsonl (not a result, so a rerun retries it) and the
next one runs; losing the model server stops the run. Exit status: 0 all episodes have a
result, 1 an episode raised or the run stopped, 2 bad arguments or a different run.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import sys
import time
import traceback
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from xsteer.check_task import _load_adapter
from xsteer.interface.policy_eval import (
    EpisodeOutcome,
    EvalConfig,
    LocalTransport,
    RemoteS1,
    RemoteS2,
    Transport,
    TransportError,
    load_policy_io,
    run_episode,
    to_result,
)
from xsteer.paths import run_dir
from xsteer.schema.command import SteerCommand
from xsteer.schema.suite import RELEASE, PlanStep, Suite, SuiteEntry, load_release
from xsteer.schema.suite import load_suite as load_suite_file

ROOT = Path(__file__).resolve().parents[1]


def _remote(address: str) -> Transport:
    from xsteer.serving.client import PolicyClient

    host, _, port = address.rpartition(":")
    if not host or not port.isdigit():
        raise ValueError(f"expected HOST:PORT, got {address!r}")
    return PolicyClient(host, int(port))


def _git_commit() -> str:
    import subprocess

    try:
        return subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
        ).strip()
    except Exception:
        return "unknown"


def load_suite(platform: str, suite: str) -> Suite:
    """``suite``: a track of the platform's release file (instruct, standard, imitate,
    imitate_human, iterate, or its version such as v1.0), dev, or a path (``file.json#track``
    for a track of another release file)."""
    if ".json" in suite:
        loaded = load_suite_file(suite)
    else:
        release = ROOT / "suites" / platform / f"{RELEASE}.json"
        track = load_release(release).track_of(suite) if release.exists() else None
        if track is not None:
            loaded = load_suite_file(release, track)
        else:
            loaded = load_suite_file(ROOT / "suites" / platform / f"{suite}.json")
    if loaded.platform != platform:
        raise ValueError(f"{suite} is a {loaded.platform} suite")
    return loaded


def native_entries(platform: str, tasks: Sequence[str], seeds: int) -> list[SuiteEntry]:
    """Unmodified platform tasks with their own instruction and success check.

    For baseline parity runs against a policy's published native results.
    """
    return [
        SuiteEntry(
            entry_id=f"{platform}-native-{task}",
            platform=platform,
            track="instruct",
            split="standard",
            base_task=task,
            task=task,
            seeds=list(range(seeds)),
            reference_plan=[PlanStep(subtask="native task", predicate="native_success")],
            notes="native task for parity runs; not a suite entry",
        )
        for task in tasks
    ]


# Formal-evaluation fields: hashed only when set, so suites without them keep their hash.
_EVAL_FIELDS = ("eval_seeds", "max_steps")


def _suite_entries_for_hash(suite: Suite) -> list[dict[str, Any]]:
    entries = suite.model_dump(mode="json")["entries"]
    for entry in entries:
        for key in _EVAL_FIELDS:
            if entry.get(key) is None:
                entry.pop(key, None)
    return entries


def evaluated_entries(suite: Suite, selected: Sequence[str] = ()) -> list[SuiteEntry]:
    """The entries a run evaluates: those with eval_seeds when the suite has any (a frozen
    suite's formal evaluation), else all; narrowed to ``selected`` ids when given."""
    formal = any(entry.evaluated for entry in suite.entries)
    pool = [entry for entry in suite.entries if entry.evaluated] if formal else list(suite.entries)
    if not selected:
        return pool
    known = {entry.entry_id for entry in suite.entries}
    unknown = set(selected) - known
    if unknown:
        raise ValueError(f"unknown entries: {sorted(unknown)}")
    outside = sorted(set(selected) - {entry.entry_id for entry in pool})
    if outside:
        raise ValueError(
            f"not part of the formal evaluation of suite {suite.suite_version}: {outside} "
            "(use the dev suite for them)"
        )
    return [entry for entry in pool if entry.entry_id in selected]


def episode_seeds(entry: SuiteEntry, first: int | None = None) -> list[int]:
    """Seeds an entry is evaluated on: eval_seeds when set, else seeds; the first N with --seeds."""
    seeds = entry.eval_seeds if entry.eval_seeds is not None else entry.seeds
    return list(seeds[:first])


def episode_config(config: EvalConfig, entry: SuiteEntry, override: int | None) -> EvalConfig:
    """Steps per episode: --max-steps, else the entry's max_steps, else the platform's limit."""
    steps = override if override is not None else entry.max_steps
    return config if steps == config.max_steps else dataclasses.replace(config, max_steps=steps)


def run_settings(
    suite: Suite,
    system: dict[str, str],
    identities: dict[str, dict[str, Any]],
    config: EvalConfig,
) -> dict[str, Any]:
    """What must not change within one run_id. Entries and seeds may be added later."""
    entries = [] if suite.suite_version == "native" else _suite_entries_for_hash(suite)
    return {
        "platform": suite.platform,
        "suite_version": suite.suite_version,
        "suite_sha256": hashlib.sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest(),
        "system": system,
        "models": identities,
        "max_steps": config.max_steps,
        "s2_interval": config.s2_interval,
        "canvas_renderer": renderer_identity(config.canvas_renderer),
    }


def renderer_identity(path: str | None) -> dict[str, str] | None:
    """How canvases were drawn: None for the default g1, else the renderer file and its hash."""
    if path is None:
        return None
    resolved = Path(path).resolve()
    return {"path": str(resolved), "sha256": hashlib.sha256(resolved.read_bytes()).hexdigest()}


def settings_conflicts(output: Path, settings: dict[str, Any]) -> list[str]:
    """Differences from the settings this run directory's results were made with."""
    results, recorded = output / "results.jsonl", output / "config.json"
    if not results.exists() or not results.read_text().strip():
        return []
    old = json.loads(recorded.read_text()).get("settings") if recorded.exists() else None
    if old is None:
        return ["the existing results have no recorded settings (older run)"]
    old, settings = _comparable(old), _comparable(settings)
    return [
        f"{key}: recorded {old.get(key)!r}, now {settings[key]!r}"
        for key in settings
        if old.get(key) != settings[key]
    ]


# Settings that do not change what a policy outputs: where a server writes its own logs (differs
# per host and worker, so a run resumed on another machine or worker is still the same run) and
# how a remote planner retries / waits on transport errors, and where a remote executor runs its
# text encoder (GPU, or CPU on cards too small for the whole model).
_LOCAL_PATH_KEYS = ("log_path", "record_dir", "max_retries", "timeout_s", "text_encoder_device")


def _comparable(settings: dict[str, Any]) -> dict[str, Any]:
    models = {}
    for part, identity in (settings.get("models") or {}).items():
        config = identity.get("config") if isinstance(identity, dict) else None
        if isinstance(config, dict):
            config = {k: v for k, v in config.items() if k not in _LOCAL_PATH_KEYS}
            identity = {**identity, "config": config}
        models[part] = identity
    return {**settings, "models": models} if "models" in settings else settings


def command_records(commands: Sequence[SteerCommand], folder: Path, stem: str) -> list[dict]:
    """The commands as JSON rows. A goal image S2 sent as bytes (left out of the JSON) is
    written to folder/stem/<step>_goal.<ext> and named, relative to folder, in the row's
    reference.goal_image_file, so a run keeps what S1 was shown."""
    rows = []
    for command in commands:
        row = command.model_dump(mode="json")
        data = command.reference.goal_image if command.reference is not None else None
        if data:
            ext = (
                ".png" if data[:4] == b"\x89PNG" else ".jpg" if data[:2] == b"\xff\xd8" else ".bin"
            )
            path = folder / stem / f"{command.t:06d}_goal{ext}"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            row["reference"]["goal_image_file"] = str(path.relative_to(folder))
        rows.append(row)
    return rows


def _append(path: Path, row: dict[str, Any]) -> None:
    with path.open("a") as file:
        file.write(json.dumps(row, default=str) + "\n")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform", required=True)
    parser.add_argument("--suite", default="dev", help="dev, vX.Y or a path (default: dev)")
    s1 = parser.add_mutually_exclusive_group(required=True)
    s1.add_argument("--s1", metavar="HOST:PORT", help="S1 policy server")
    s1.add_argument("--s1-policy", metavar="NAME", help="load policies/NAME in this process")
    parser.add_argument(
        "--set",
        nargs="+",
        action="extend",
        default=[],
        metavar="KEY=VALUE",
        help="deploy.yml overrides for --s1-policy",
    )
    parser.add_argument("--s2", metavar="HOST:PORT", help="S2 planner server (optional)")
    parser.add_argument("--s2-interval", type=int, metavar="STEPS")
    parser.add_argument(
        "--canvas-renderer",
        metavar="FILE.py",
        help="file with render(image, marks) that draws canvases for S1 "
        "(default: g1, as training's overlay.jpg; see examples/canvas_renderers/)",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        help="control steps per episode (default: the platform's own episode limit)",
    )
    parser.add_argument(
        "--native-task",
        nargs="+",
        action="extend",
        default=[],
        metavar="TASK",
        help="evaluate unmodified platform tasks (seeds 0..N-1, N from --seeds) instead of a suite",
    )
    parser.add_argument("--entry", nargs="+", action="extend", default=[], metavar="ID")
    parser.add_argument("--seeds", type=int, metavar="N", help="first N seeds of each entry")
    parser.add_argument("--system", help="name in results (default: policy name)")
    parser.add_argument("--run-id", default=time.strftime("eval-%Y%m%d-%H%M%S"))
    parser.add_argument("--output", type=Path, help="default: $XSTEER_OUTPUT/runs/<run_id>")
    parser.add_argument(
        "--video", action="store_true", help="write videos/<entry>__<seed>.mp4 (needs ffmpeg)"
    )
    args = parser.parse_args(argv)
    if (args.max_steps is not None and args.max_steps < 1) or (
        args.seeds is not None and args.seeds < 1
    ):
        parser.error("--max-steps and --seeds must be positive")
    if args.native_task and args.seeds is None:
        parser.error("--native-task needs --seeds")

    if args.native_task:
        suite = Suite(
            suite_version="native",
            platform=args.platform,
            entries=native_entries(args.platform, args.native_task, args.seeds),
        )
    else:
        suite = load_suite(args.platform, args.suite)
    try:
        entries = evaluated_entries(suite, args.entry)
    except ValueError as err:
        parser.error(str(err))
    planned = sum(len(episode_seeds(entry, args.seeds)) for entry in entries)
    print(
        f"{args.platform} suite {suite.suite_version}: {len(entries)} entries, "
        f"{planned} episodes{' (formal evaluation)' if any(e.evaluated for e in entries) else ''}"
    )

    if args.s1:
        s1_transport = _remote(args.s1)
    else:
        from xsteer.serving.load import load_model, parse_overrides

        s1_transport = LocalTransport(load_model(args.s1_policy, parse_overrides(args.set)))
    s1_client = RemoteS1(s1_transport)
    s2_client = RemoteS2(_remote(args.s2)) if args.s2 else None
    identities = {"s1": s1_client.identity}
    system = {"s1": args.system or args.s1_policy or s1_client.identity.get("policy") or args.s1}
    if s2_client is not None:
        identities["s2"] = s2_client.identity
        system["s2"] = s2_client.identity.get("policy") or args.s2
    models = {
        part: {key: identity[key] for key in ("policy", "checkpoint") if identity.get(key)}
        for part, identity in identities.items()
    }
    config = EvalConfig(
        max_steps=args.max_steps,
        s2_interval=args.s2_interval,
        canvas_renderer=args.canvas_renderer,
    )

    output = args.output or run_dir(args.run_id)
    settings = run_settings(suite, system, identities, config)
    if conflicts := settings_conflicts(output, settings):
        for transport in (s1_transport, s2_client.transport if s2_client else None):
            if transport is not None:
                transport.close()
        print(f"{output} holds results of a different run; use a new --run-id:", file=sys.stderr)
        for conflict in conflicts:
            print(f"  {conflict}", file=sys.stderr)
        return 2
    (output / "commands").mkdir(parents=True, exist_ok=True)
    results_path, errors_path = output / "results.jsonl", output / "errors.jsonl"
    done = set()
    if results_path.exists():
        for line in results_path.read_text().splitlines():
            row = json.loads(line)
            done.add((row["entry_id"], row["seed"]))
    commit = _git_commit()
    arguments = list(argv if argv is not None else sys.argv[1:])
    if not done:
        (output / "config.json").write_text(
            json.dumps(
                {
                    "argv": arguments,
                    "suite_version": suite.suite_version,
                    "system": system,
                    "settings": settings,
                },
                indent=2,
            )
        )
    _append(
        output / "invocations.jsonl",
        {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "argv": arguments, "git_commit": commit},
    )

    adapter = _load_adapter(args.platform)
    io = load_policy_io(adapter)
    successes = total = errors = 0
    status = 1
    try:
        with results_path.open("a") as results:
            for entry in entries:
                entry_config = episode_config(config, entry, args.max_steps)
                for seed in episode_seeds(entry, args.seeds):
                    if (entry.entry_id, seed) in done:
                        continue
                    try:
                        outcome = _episode(
                            adapter,
                            entry,
                            seed,
                            s1_client,
                            entry_config,
                            s2_client,
                            io,
                            output,
                            args,
                        )
                    except TransportError:
                        raise  # no later episode can work without the model
                    except Exception as exc:
                        errors += 1
                        traceback.print_exc()
                        _append(
                            errors_path,
                            {
                                "entry_id": entry.entry_id,
                                "seed": seed,
                                "error": f"{type(exc).__name__}: {exc}",
                                "traceback": traceback.format_exc(),
                                "git_commit": commit,
                            },
                        )
                        print(f"{entry.entry_id} seed {seed}: error ({type(exc).__name__}: {exc})")
                        continue
                    rubric_path = output / "rubric" / f"{entry.entry_id}__{seed}.json"
                    rubric_path.parent.mkdir(parents=True, exist_ok=True)
                    rubric_path.write_text(
                        json.dumps(
                            {
                                "success": outcome.success,
                                "steps": outcome.steps,
                                "rubric": outcome.rubric,
                            },
                            indent=2,
                            default=str,
                        )  # fmt: skip
                    )
                    stem = f"{entry.entry_id}__{seed}"
                    rows = command_records(outcome.commands, output / "commands", stem)
                    log = output / "commands" / f"{stem}.json"
                    log.write_text(json.dumps(rows, indent=2))
                    result = to_result(
                        outcome,
                        run_id=args.run_id,
                        suite_version=suite.suite_version,
                        entry=entry,
                        seed=seed,
                        system=system,
                        git_commit=commit,
                        command_log_uri=str(log),
                        models=models,
                    )
                    results.write(result.model_dump_json() + "\n")
                    results.flush()
                    successes += outcome.success
                    total += 1
                    print(
                        f"{entry.entry_id} seed {seed}: "
                        f"{'success' if outcome.success else 'fail'} ({outcome.steps} steps)"
                    )
        status = 1 if errors else 0
    except BaseException:
        # Print before cleanup: closing an Isaac app can end the process before the
        # exception propagates (fast shutdown), and the traceback would be lost.
        traceback.print_exc()
        raise
    finally:
        print(f"{successes}/{total} new episodes succeeded; results in {results_path}")
        if errors:
            print(f"{errors} episodes raised and have no result; see {errors_path}")
        for transport in (s1_transport, s2_client.transport if s2_client else None):
            if transport is not None:
                transport.close()
        sys.stdout.flush()
        sys.stderr.flush()
        if getattr(adapter, "close_ends_process", False):
            # Isaac's shutdown ends the process with status 0, also from its exit hooks.
            # Everything is on disk by now; report the real status instead.
            os._exit(status)
        if hasattr(adapter, "close"):
            adapter.close()
    return status


def _episode(adapter, entry, seed, s1, config, s2, io, output: Path, args) -> EpisodeOutcome:
    video = None
    if args.video:
        from xsteer.interface.video import EpisodeVideo

        fps = io.embodiment.control_hz or 25.0
        video = EpisodeVideo(output / "videos" / f"{entry.entry_id}__{seed}.mp4", fps=fps)
    try:
        return run_episode(
            adapter, entry, seed, s1, config, s2, io, on_step=video.add if video else None
        )
    finally:
        if video is not None:
            video.close()
