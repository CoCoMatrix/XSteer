"""Check platform tasks and write a report for human review."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from collections import defaultdict, deque
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from inspect import isclass
from pathlib import Path
from textwrap import fill
from typing import TYPE_CHECKING, Any

import numpy as np

from xsteer.paths import check_task_dir
from xsteer.platform import PlatformAdapter
from xsteer.schema.suite import SuiteEntry
from xsteer.suite_builder import collect_entries

if TYPE_CHECKING:
    from PIL import Image

Solver = Callable[[PlatformAdapter, SuiteEntry], None]
Frames = tuple["Image.Image", "Image.Image"]


def _load_adapter(platform: str) -> PlatformAdapter:
    module = importlib.import_module(f"platforms.{platform}.adapter")
    classes = [
        cls
        for cls in vars(module).values()
        if isclass(cls) and issubclass(cls, PlatformAdapter) and cls.__module__ == module.__name__
    ]
    if len(classes) != 1:
        raise ValueError(f"{module.__name__} must define one PlatformAdapter subclass")
    return classes[0]()


def _same_state(first: Any, second: Any) -> bool:
    if type(first) is not type(second):
        return False
    if isinstance(first, Mapping):
        return first.keys() == second.keys() and all(
            _same_state(value, second[key]) for key, value in first.items()
        )
    if isinstance(first, (tuple, list, deque)):
        if isinstance(first, deque) and first.maxlen != second.maxlen:
            return False
        return len(first) == len(second) and all(
            _same_state(a, b) for a, b in zip(first, second, strict=True)
        )
    if isinstance(first, np.ndarray):
        return bool(np.array_equal(first, second))
    return bool(first == second)


def _reset_issues(adapter: PlatformAdapter) -> list[str]:
    issues = []
    for name, obj in adapter.reset_objects().items():
        if not obj.supported:
            issues.append(f"{name} has no support inside the workspace")
        if not (0 <= obj.linear_speed <= 0.02 and 0 <= obj.angular_speed <= 0.2):
            issues.append(
                f"{name} is still moving ({obj.linear_speed:.3g} m/s, "
                f"{obj.angular_speed:.3g} rad/s)"
            )
    return [*issues, *adapter.reset_issues()]


def _check_entry(
    adapter: PlatformAdapter,
    entry: SuiteEntry,
    solve: Solver,
    peers: Sequence[SuiteEntry],
    seeds: Sequence[int],
    noop_steps: int,
) -> tuple[dict[str, Any], Frames | None]:
    failures = []
    warnings = []
    solved_seeds = []
    unsolved_seeds = []
    review_seed = None
    review_solved = False
    frames = None
    for seed in seeds:
        prefix = f"{entry.entry_id}, seed {seed}"
        check = "builds"
        try:
            adapter.reset(entry, seed)
            before = deepcopy(adapter.get_state())
            adapter.reset(entry, seed)
            if not _same_state(before, adapter.get_state()):
                raise ValueError("simulator states differ between resets")

            check = "not trivial"
            if adapter.check_success(entry)["success"]:
                raise ValueError("success is true at reset")
            step = 0
            step_limit = max(noop_steps, adapter.success_window_steps)
            while step < noop_steps or not adapter.success_window_elapsed(step):
                if step == step_limit:
                    raise ValueError("noop steps did not fill the success window")
                step += 1
                adapter.step(adapter.noop_action())
                if adapter.check_success(entry)["success"]:
                    raise ValueError(f"success is true after {step} noop steps")

            check = "reset validity"
            issues = _reset_issues(adapter)
            if issues:
                detail = "; ".join(issues)
                if not adapter.is_official_task(entry):
                    raise ValueError(detail)
                warnings.append(f"{prefix} [{check}] {detail}")

            check = "solvable"
            adapter.reset(entry, seed)
            capture = not review_solved
            if capture:
                check = "review image"
                initial = _capture_frame(adapter)
            check = "solvable"
            solve(adapter, entry)
            solved = bool(adapter.check_success(entry)["success"])
            (solved_seeds if solved else unsolved_seeds).append(seed)
            if capture and (frames is None or solved):
                check = "review image"
                frames = initial, _capture_frame(adapter)
                review_seed = seed
                review_solved = solved
        except Exception as err:
            failures.append(f"{prefix} [{check}] {str(err) or type(err).__name__}")
            continue

        if solved and peers:
            try:
                snapshot = deepcopy(adapter.get_state())
                expected = adapter.state_for_comparison(snapshot)
            except Exception as err:
                detail = str(err) or type(err).__name__
                failures.append(f"{prefix} [distinguishable] {detail}")
                continue
            for peer in peers:
                try:
                    adapter.reset(peer, seed)
                    if _same_state(expected, adapter.state_for_comparison(adapter.get_state())):
                        raise ValueError("peer reset already matches the solved simulator state")
                    adapter.set_state(deepcopy(snapshot))
                    if not _same_state(expected, adapter.state_for_comparison(adapter.get_state())):
                        raise ValueError("simulator state was not restored")
                    if adapter.check_success(peer)["success"]:
                        raise ValueError("peer also succeeds on the solved state")
                except Exception as err:
                    detail = str(err) or type(err).__name__
                    failures.append(f"{prefix} [distinguishable] {peer.entry_id}: {detail}")

    solved_count = len(solved_seeds)
    attempted = solved_count + len(unsolved_seeds)
    if attempted == len(seeds) and 5 * solved_count < 4 * attempted:
        failed = ", ".join(f"seed {seed}" for seed in unsolved_seeds)
        failures.append(
            f"{entry.entry_id}, {failed} [solvable] "
            f"{solved_count}/{attempted} seeds solved (need at least 80%)"
        )

    return {
        "entry_id": entry.entry_id,
        "seeds": list(seeds),
        "solved_seeds": solved_seeds,
        "unsolved_seeds": unsolved_seeds,
        "review_seed": review_seed,
        "failures": failures,
        "warnings": warnings,
    }, frames


def _capture_frame(adapter: PlatformAdapter) -> Image.Image:
    from PIL import Image

    frame = Image.fromarray(adapter.frame()).copy()
    frame.thumbnail((320, 180))
    return frame


def _write_review(rows: Sequence[tuple[str, Frames | None]], path: Path) -> None:
    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.load_default(size=16)
    captions = [fill(text, width=36) for text, _ in rows]
    heights = [max(192, 24 * len(text.splitlines()) + 12) for text in captions]
    sheet = Image.new("RGB", (1024, 32 + sum(heights)), "white")
    draw = ImageDraw.Draw(sheet)
    columns = (8, 368, 696)
    for x, label in zip(columns, ("Instruction", "Initial", "Final"), strict=True):
        draw.text((x, 8), label, fill="black", font=font)
    y = 32
    for caption, (_, frames), height in zip(captions, rows, heights, strict=True):
        draw.line((0, y, sheet.width, y), fill="#cccccc")
        draw.multiline_text((columns[0], y + 6), caption, fill="black", font=font)
        if frames is not None:
            for x, frame in zip(columns[1:], frames, strict=True):
                sheet.paste(frame, (x, y + 6))
        else:
            draw.text((columns[1], y + 6), "No frames available", fill="black", font=font)
        y += height
    sheet.save(path)


def check_tasks(
    adapter: PlatformAdapter,
    entries: Sequence[SuiteEntry],
    solvers: Mapping[str, Solver],
    output: Path,
    *,
    entry_ids: Sequence[str] = (),
    seeds: int | None = None,
    noop_steps: int = 10,
) -> list[str]:
    """Check selected entries on their suite seeds and return the failure messages."""
    by_id = {entry.entry_id: entry for entry in entries}
    unknown = set(entry_ids) - by_id.keys()
    if unknown:
        raise ValueError(f"unknown entry IDs: {', '.join(sorted(unknown))}")
    selected = (
        [by_id[entry_id] for entry_id in dict.fromkeys(entry_ids)]
        if entry_ids
        else [entry for entry in entries if entry.task in solvers]
    )
    if not selected:
        raise ValueError("no entries have registered task solvers")

    groups: dict[str | None, list[SuiteEntry]] = defaultdict(list)
    for entry in entries:
        if entry.counterfactual_group is not None:
            groups[entry.counterfactual_group].append(entry)

    results, rows, failures = [], [], []
    for entry in selected:
        peers = [
            peer
            for peer in groups.get(entry.counterfactual_group, [])
            if peer.entry_id != entry.entry_id
        ]
        entry_seeds = entry.seeds[:seeds]
        solve = solvers.get(entry.task)
        if solve is None:
            raise ValueError(
                f"{entry.entry_id}, seed {entry_seeds[0]} [solvable] "
                f"no solver registered for task {entry.task!r}"
            )
        result, frames = _check_entry(adapter, entry, solve, peers, entry_seeds, noop_steps)
        results.append(result)
        rows.append((entry.instruction or entry.entry_id, frames))
        failures.extend(result["failures"])
        for warning in result["warnings"]:
            print(f"warning: {warning}", file=sys.stderr)

    output.mkdir(parents=True, exist_ok=True)
    summary = {"platform": adapter.name, "passed": not failures, "entries": results}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    _write_review(rows, output / "review.jpg")
    return failures


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform", required=True)
    parser.add_argument("--entry", nargs="+", action="extend", default=[], metavar="ID")
    parser.add_argument(
        "--seeds", type=int, metavar="N", help="check the first N suite seeds (default: all)"
    )
    parser.add_argument(
        "--noop-steps",
        type=int,
        default=10,
        metavar="N",
        help="default: 10, at least the success window",
    )
    parser.add_argument("--output", type=Path, help="default: $XSTEER_OUTPUT/check_task/<platform>")
    parser.add_argument(
        "--suite",
        help="take the entries from suites/<platform>/<SUITE>.json (or a .json path) instead of "
        "platforms/<platform>/variants/<track>/",
    )
    args = parser.parse_args(argv)
    if (args.seeds is not None and args.seeds < 1) or args.noop_steps < 0:
        parser.error("--seeds must be positive and --noop-steps must be nonnegative")

    try:
        output = args.output or check_task_dir(args.platform)
        if args.suite:
            from xsteer.evaluate import load_suite

            entries = load_suite(args.platform, args.suite).entries
        else:
            entries = collect_entries(args.platform)
        solvers = importlib.import_module(f"platforms.{args.platform}.tasks").SOLVERS
        failures = check_tasks(
            _load_adapter(args.platform),
            entries,
            solvers,
            output,
            entry_ids=args.entry,
            seeds=args.seeds,
            noop_steps=args.noop_steps,
        )
    except (ImportError, OSError, RuntimeError, ValueError) as err:
        print(f"check_task: {err}", file=sys.stderr)
        return 1
    for failure in failures:
        print(failure, file=sys.stderr)
    print(f"wrote {output / 'summary.json'} and {output / 'review.jpg'}")
    return int(bool(failures))
