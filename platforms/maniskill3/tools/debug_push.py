"""Debug one entry: python platforms/maniskill3/tools/debug_push.py <entry_id> [seed]"""

import sys

import numpy as np

from platforms.maniskill3.adapter import ManiSkill3Adapter
from platforms.maniskill3.tasks import solvers
from xsteer.suite_builder import collect_entries

entry = {e.entry_id: e for e in collect_entries("maniskill3")}[sys.argv[1]]
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
a = ManiSkill3Adapter()
a.reset(entry, seed)
ex = solvers.Expert(a)
orig = ex.planner.planner.plan_screw


def traced(goal, qpos, **kw):
    r = orig(goal, qpos, **kw)
    if r["status"] != "Success":
        print(
            "  screw fail", r["status"], "goal", np.round(goal[:3], 3), "tcp", np.round(ex.tcp(), 3)
        )
        ik = ex.planner.planner.IK(goal, qpos)
        print("  IK", ik[0])
    return r


ex.planner.planner.plan_screw = traced
try:
    ex.run(a.condition(entry))
except solvers.PlanningFailed as err:
    print("FAILED", err)
for name in a.base.objs:
    print(name, np.round(ex.obj_pos(name), 3))
for m in a.scene.markers:
    print("marker", m.name, np.round(a.base.marker_xyz(m.name), 3))
print(a.check_success(entry))
