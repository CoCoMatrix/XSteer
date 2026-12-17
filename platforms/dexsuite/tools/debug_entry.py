"""Run one entry through reset, noop, solve and scoring with full tracebacks.

python platforms/dexsuite/tools/debug_entry.py <entry_id> [seed]
"""

from __future__ import annotations

import sys
import time

from platforms.dexsuite.adapter import DexSuiteAdapter
from platforms.dexsuite.tasks import SOLVERS
from xsteer.suite_builder import collect_entries


def main() -> None:
    entry_id = sys.argv[1]
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    entries = {e.entry_id: e for e in collect_entries("dexsuite")}
    entry = entries[entry_id]
    adapter = DexSuiteAdapter()
    t = time.time()
    adapter.reset(entry, seed)
    print(f"reset {time.time() - t:.1f}s")
    print("reset objects", adapter.reset_objects(), adapter.reset_issues())
    print("at reset", adapter.check_success(entry))
    for _ in range(10):
        adapter.step(adapter.noop_action())
    print("after noop", adapter.check_success(entry))
    adapter.reset(entry, seed)
    t = time.time()
    SOLVERS[entry.task](adapter, entry)
    print(f"solved in {time.time() - t:.1f}s", adapter.check_success(entry))
    print("events", adapter.monitor.first)
    for peer in entries.values():
        if peer.counterfactual_group == entry.counterfactual_group and peer is not entry:
            print("peer", peer.entry_id, adapter.monitor.rubric(adapter.condition(peer)))


if __name__ == "__main__":
    main()
