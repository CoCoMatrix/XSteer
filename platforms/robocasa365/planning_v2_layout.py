"""Audit policy-independent initial state, geometry and controller across native resets."""

import argparse
import json
from pathlib import Path

import numpy as np

from xsteer.evaluate import load_suite

from .adapter import RoboCasa365Adapter
from .ep_probe import base_pose
from .execution_v2_layout import digest
from .execution_v2_reference import plain


def capture(entry, condition, layout):
    a = RoboCasa365Adapter()
    try:
        entry = entry.model_copy(
            update={
                "task_kwargs": {
                    **entry.task_kwargs,
                    "layout_seed": layout,
                    "planning_condition": condition,
                }
            }
        )
        a.reset(entry, 0)
        e = a.env
        s = a.get_state()
        m = e.sim.model
        d = e.sim.data
        names = [n for n in m.geom_names if n and ("planning_" in n or "flange" in n)]
        return dict(
            condition=e.condition,
            base=base_pose(e),
            doors=e.door_angles() if hasattr(e, "door_angles") else [],
            objects={n: e.pose(n) for n in e.objects},
            fixture={n: d.get_geom_xpos(n).copy() for n in names},
            initial_success=bool(e._check_success()),
            layout=layout,
            hash=digest(
                {
                    k: s[k]
                    for k in (
                        "integration",
                        "goals",
                        "gripper",
                        "parameters",
                        "timestep",
                        "cur_time",
                    )
                }
            ),
        )
    finally:
        if a.env:
            a.env.close()


def main(task, out):
    entry = next(
        x for x in load_suite("robocasa365", "iterate").entries if x.entry_id == "RC-P-" + task
    )
    data = []
    for condition in ("A", "B"):
        r = [capture(entry, condition, x) for x in [0, 9, 9]]
        data.append(
            dict(
                condition=condition,
                episode1=r[0],
                without=r[1],
                with_history=r[2],
                same_branches=r[1]["hash"] == r[2]["hash"],
                base_position_change_m=np.linalg.norm(r[0]["base"][:2] - r[1]["base"][:2]),
            )
        )
    with out.open("x") as f:
        json.dump(data, f, default=plain, indent=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task")
    p.add_argument("out", type=Path)
    args = p.parse_args()
    main(args.task, args.out)
