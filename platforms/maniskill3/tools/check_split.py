"""Run check_task on the entries of one split (or one design group), one process per call.

python platforms/maniskill3/tools/check_split.py <split|MS-XX-NN> <output dir> [--seeds N]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from platforms.maniskill3.adapter import ManiSkill3Adapter
from platforms.maniskill3.tasks import SOLVERS
from xsteer.check_task import check_tasks
from xsteer.suite_builder import collect_entries


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("selector")
    parser.add_argument("output", type=Path)
    parser.add_argument("--seeds", type=int)
    args = parser.parse_args()
    entries = collect_entries("maniskill3")
    sel = args.selector
    chosen = [
        e.entry_id for e in entries if e.split.value == sel or f"design:{sel}" in e.factor_tags
    ]
    print(f"{len(chosen)} entries", flush=True)
    failures = check_tasks(
        ManiSkill3Adapter(), entries, SOLVERS, args.output, entry_ids=chosen, seeds=args.seeds
    )
    for failure in failures:
        print(failure, file=sys.stderr)
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(main())
