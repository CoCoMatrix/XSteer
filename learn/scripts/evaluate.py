"""Evaluate one system on one platform. Run inside that platform's simulator environment.

    python scripts/evaluate.py --platform robotwin --system configs/systems/<name>.yaml \
        --track instruct --split spatial --seeds 2 --out runs/<name>.jsonl
"""

from __future__ import annotations

import argparse
import importlib
import subprocess
import time
import uuid
from inspect import isclass
from pathlib import Path

import yaml
from xsteer.platform import PlatformAdapter
from xsteer.suite_builder import collect_entries

from xsteer_learn import build_system, run_imitate, run_instruct, run_iterate
from xsteer_learn.results import Record, write

BENCH_TRACK = {"instruct": "instruct", "imitate": "imitate", "iterate": "iterate"}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--platform", required=True)
    p.add_argument("--system", required=True, help="YAML system config")
    p.add_argument("--track", choices=BENCH_TRACK, default="instruct")
    p.add_argument("--split", nargs="*", help="only these splits")
    p.add_argument("--entry", nargs="*", help="only these entry ids")
    p.add_argument("--seeds", type=int, help="first N registered seeds per entry (default: all)")
    p.add_argument("--max-steps", type=int, help="used when the entry declares no step budget")
    p.add_argument(
        "--condition",
        choices=["real", "blind", "placebo"],
        default="real",
        help="Iterate record condition (mismatched: use the Python API)",
    )
    p.add_argument("--with-instruction", action="store_true", help="Imitate: also give the task")
    p.add_argument("--out", required=True, help="JSON lines file to append to")
    args = p.parse_args()

    system = build_system(yaml.safe_load(Path(args.system).read_text()))
    adapter = load_adapter(args.platform)
    entries = [
        e
        for e in collect_entries(args.platform)
        if e.track.value == BENCH_TRACK[args.track]
        and (not args.split or e.split.value in args.split)
        and (not args.entry or e.entry_id in args.entry)
    ]
    if not entries:
        raise SystemExit("no entries match")
    run_id, commit = uuid.uuid4().hex[:12], _git_commit()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    for entry in entries:
        max_steps = entry.task_kwargs.get("step_budget") or args.max_steps
        if max_steps is None:
            raise SystemExit(f"{entry.entry_id}: no step budget; pass --max-steps")
        for seed in entry.seeds[: args.seeds]:
            start = time.time()
            if args.track == "instruct":
                rollouts = run_instruct(adapter, entry, seed, system, max_steps=max_steps)
            elif args.track == "imitate":
                rollouts = run_imitate(
                    adapter,
                    entry,
                    seed,
                    system,
                    max_steps=max_steps,
                    with_instruction=args.with_instruction,
                )
            else:
                rollouts = run_iterate(
                    adapter, entry, seed, system, max_steps=max_steps, condition=args.condition
                )
            solved = next((i + 1 for i, r in enumerate(rollouts) if r.success), None)
            record = Record(
                run_id=run_id,
                suite_version="dev",
                entry_id=entry.entry_id,
                seed=seed,
                system=system.describe(),
                success=solved is not None,
                attempts=len(rollouts),
                success_at_attempt=solved,
                git_commit=commit,
                platform=args.platform,
                track=args.track,
                split=entry.split.value,
                group=entry.counterfactual_group,
                condition=args.condition if args.track == "iterate" else None,
                steps=sum(r.steps for r in rollouts),
            )
            record.cost.wall_s = time.time() - start
            write([record], args.out)
            print(f"{entry.entry_id} seed={seed} success={record.success}", flush=True)


def load_adapter(platform: str) -> PlatformAdapter:
    module = importlib.import_module(f"platforms.{platform}.adapter")
    classes = [
        c
        for c in vars(module).values()
        if isclass(c) and issubclass(c, PlatformAdapter) and c.__module__ == module.__name__
    ]
    if len(classes) != 1:
        raise ValueError(f"{module.__name__} must define one PlatformAdapter subclass")
    return classes[0]()


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


if __name__ == "__main__":
    main()
