"""Solve one condition step by step and print the quantities its rubric looks at.

python platforms/dexsuite/tools/explain.py DS-RB-05 A [B ...]
"""

import sys

import numpy as np

from platforms.dexsuite.adapter import DexSuiteAdapter
from platforms.dexsuite.scenes import SCENES
from platforms.dexsuite.tasks.solvers import _do, settle_until_rest
from xsteer.suite_builder import collect_entries


def show(adapter, step):
    m = adapter.monitor
    if step.kind in ("reach", "via", "lift"):
        print("   ", step.key, "holds", m.holds(step), "tcp", np.round(m.tcp(), 3))
        return
    pos = m._pos(step.obj)
    lo, hi = m._aabb(step.obj)
    ent = adapter.env.entities[step.obj]
    lin, ang = (float(np.linalg.norm(x.cpu().numpy())) for x in (ent.get_vel(), ent.get_ang()))
    print(
        "   ",
        step.key,
        "holds",
        m.holds(step),
        "resting",
        m.resting(step.obj),
        "speed",
        round(lin, 3),
        round(ang, 2),
        "held",
        step.obj in m.held,
        "pos",
        np.round(pos, 3),
        "bottom",
        round(float(lo[2]), 3),
    )
    if step.kind in ("in", "on"):
        s_lo, s_hi = m._support_aabb(step.target)
        print("      support lo", np.round(s_lo, 3), "hi", np.round(s_hi, 3))
    elif step.kind in ("place", "push"):
        for t in step.target.split("|"):
            print("      marker", t, np.round(m._marker(t), 3), "support_z", m._support_z(t))


group, conds = sys.argv[1], sys.argv[2:]
group, _, hand = group.partition("@")  # DS-SE-13@allegro picks the embodiment
scene = SCENES[group]
hand = hand or scene.embodiments[0]
entries = [
    e
    for e in collect_entries("dexsuite")
    if e.task == scene.task and e.task_kwargs["gripper"] == hand
]
adapter = DexSuiteAdapter()
for name in conds or list(scene.conditions):
    entry = next(e for e in entries if e.task_kwargs["condition"] == name)
    adapter.reset(entry, 0)
    cond = scene.conditions[name]
    print("==", group, name, cond.instruction, flush=True)
    for step in cond.steps:
        _do(adapter, step, scene.waypoints.get(name, {}))
        show(adapter, step)
    settle_until_rest(adapter, cond)
    for step in cond.steps:
        show(adapter, step)
    print("   rubric", adapter.check_success(entry)["rubric"], flush=True)
