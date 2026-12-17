"""Debug entries: rubric at reset and after solving, unsupported objects, goal bounding boxes.

Usage: python -m platforms.robolab.tools.debug_entry <entry_id> ..."""

import sys

from platforms.robolab.adapter import RoboLabAdapter
from platforms.robolab.tasks.solvers import solve
from xsteer.suite_builder import collect_entries

ids = sys.argv[1:]
entries = {e.entry_id: e for e in collect_entries("robolab")}
ad = RoboLabAdapter()
for eid in sorted(ids, key=lambda i: entries[i].task):
    e = entries[eid]
    ad.reset(e, 0)
    from robolab.core.world.world_state import get_world

    w = get_world(ad.env)
    print("==", eid, "reset rubric", ad.check_success(e)["rubric"], flush=True)
    for o in ad.objects:
        sup = [
            s
            for s in ["table", *ad.objects]
            if s != o and bool(w.is_supported_on_surface(o, s, env_id=0))
        ]
        if not sup:
            p = ad.env.scene[o].data.root_pos_w[0] - ad.env.scene.env_origins[0]
            print("   nosupport", o, [round(float(v), 3) for v in p], flush=True)
    try:
        solve(ad, e)
    except Exception as ex:  # noqa: BLE001
        print("   solve error", repr(ex), flush=True)
    print("   after", ad.check_success(e), flush=True)
    cond = ad.condition(e)
    for s in cond.steps:
        for n in (s.obj, s.target):
            c, cen = w.get_bbox(n)
            z = c[0][:, 2]
            centre = [round(float(v), 3) for v in cen[0]]
            zr = f"zmin={float(z.min()):.3f} zmax={float(z.max()):.3f}"
            print(f"   {n}: cen={centre} {zr}", flush=True)
