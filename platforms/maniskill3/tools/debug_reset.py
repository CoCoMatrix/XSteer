"""Diff the states of repeated same-seed resets: debug_reset.py ENTRY_ID [seed] [n]"""

from __future__ import annotations

import sys

import numpy as np

from platforms.maniskill3.adapter import ManiSkill3Adapter
from xsteer.suite_builder import collect_entries

entry = next(e for e in collect_entries("maniskill3") if e.entry_id == sys.argv[1])
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
n = int(sys.argv[3]) if len(sys.argv) > 3 else 4
adapter = ManiSkill3Adapter()
prev = None
for k in range(n):
    adapter.reset(entry, seed)
    sim = adapter.get_state()["sim"]
    flat = {
        f"{group}/{name}": np.asarray(v).reshape(-1)
        for group, items in sim.items()
        if isinstance(items, dict)
        for name, v in items.items()
    }
    if prev is not None:
        for key, v in flat.items():
            if not np.array_equal(v, prev[key]):
                idx = np.nonzero(v != prev[key])[0]
                print(k, key, idx.tolist(), float(np.max(np.abs(v - prev[key]))), flush=True)
    print("reset", k, "done", flush=True)
    prev = flat
