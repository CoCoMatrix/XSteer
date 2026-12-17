"""Reset one entry twice with the same seed and print where the snapshots differ."""

import sys
from copy import deepcopy

import numpy as np

from platforms.dexsuite.adapter import DexSuiteAdapter
from xsteer.suite_builder import collect_entries


def walk(a, b, path=""):
    if isinstance(a, dict):
        for k in a:
            yield from walk(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, (list, tuple)):
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            yield from walk(x, y, f"{path}[{i}]")
    elif isinstance(a, np.ndarray):
        if not np.array_equal(a, b):
            yield path, float(np.max(np.abs(a.astype(float) - b.astype(float))))
    elif a != b:
        yield path, repr((a, b))[:120]


entries = {e.entry_id: e for e in collect_entries("dexsuite")}
adapter = DexSuiteAdapter()
for eid in sys.argv[1:]:
    entry = entries[eid]
    for seed in range(3):
        adapter.reset(entry, seed)
        first = deepcopy(adapter.get_state())
        adapter.reset(entry, seed)
        diffs = list(walk(first, adapter.get_state()))
        print("DIFF", eid, seed, diffs[:12], flush=True)
