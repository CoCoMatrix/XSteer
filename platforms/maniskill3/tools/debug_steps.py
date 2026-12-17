"""Print object positions after each solved step: debug_steps.py ENTRY_ID [seed]"""

from __future__ import annotations

import sys

import numpy as np

from platforms.maniskill3.adapter import ManiSkill3Adapter
from platforms.maniskill3.tasks.solvers import Expert
from xsteer.suite_builder import collect_entries

entry = next(e for e in collect_entries("maniskill3") if e.entry_id == sys.argv[1])
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
adapter = ManiSkill3Adapter()
adapter.reset(entry, seed)
env = adapter.base
names = [o.name for o in env.SCENE.objects]
expert = Expert(adapter)


def show(step):
    pos = {n: np.round(expert.obj_pos(n), 3).tolist() for n in names}
    print(step.kind, step.obj, step.target, pos, flush=True)


try:
    expert.run(env.SCENE.conditions[entry.task_kwargs["condition"]], show)
finally:
    m = adapter.monitor
    for _ in range(6):
        expert.hold_still(20)
        speeds = {n: np.round(m._speed(n), 3).tolist() for n in m.movable}
        where = {n: np.round(expert.obj_pos(n), 3).tolist() for n in names}
        print("t", m.t, speeds, where, "tcp", np.round(m.tcp(), 3).tolist())
    print("rubric", adapter.check_success(entry)["rubric"])
    print("held", m.held, "speeds", {n: np.round(m._speed(n), 3).tolist() for n in m.movable})
    for n in names:
        lo, hi = m.aabb(n)
        print(n, "aabb", np.round(lo, 3).tolist(), np.round(hi, 3).tolist())
