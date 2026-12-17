"""Show which state fields differ after a snapshot is restored: debug_restore.py ENTRY_ID"""

from __future__ import annotations

import sys
from copy import deepcopy

import numpy as np

from platforms.maniskill3.adapter import ManiSkill3Adapter
from xsteer.suite_builder import collect_entries

entry = next(e for e in collect_entries("maniskill3") if e.entry_id == sys.argv[1])
adapter = ManiSkill3Adapter()
adapter.reset(entry, 0)
for _ in range(5):
    adapter.step(adapter._last_action)
snap = deepcopy(adapter.get_state())
adapter.reset(entry, 1)
adapter.set_state(deepcopy(snap))
back = adapter.get_state()


def diff(a, b, path=""):
    if isinstance(a, dict):
        for k in set(a) | set(b):
            if k not in a or k not in b:
                print("missing", path + "/" + str(k))
            else:
                diff(a[k], b[k], path + "/" + str(k))
    elif isinstance(a, (list, tuple)) and a and isinstance(a[0], (dict, list, tuple)):
        for i, (x, y) in enumerate(zip(a, b, strict=False)):
            diff(x, y, f"{path}[{i}]")
    else:
        try:
            x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
            if x.shape != y.shape or not np.allclose(x, y, atol=0, rtol=0):
                d = np.max(np.abs(x - y)) if x.shape == y.shape else "shape"
                print("diff", path, d, type(a).__name__, type(b).__name__)
        except Exception:
            if a != b:
                print("diff", path, repr(a)[:80], repr(b)[:80])


diff(snap, back)
a = np.asarray(snap["sim"]["articulations"]["panda_wristcam"]).reshape(-1)
b = np.asarray(back["sim"]["articulations"]["panda_wristcam"]).reshape(-1)
print("len", a.size, "idx", np.nonzero(a != b)[0].tolist())
# does a second round trip converge?
adapter.set_state(deepcopy(back))
again = np.asarray(adapter.get_state()["sim"]["articulations"]["panda_wristcam"]).reshape(-1)
print("second trip idx", np.nonzero(again != b)[0].tolist())
print("done")
