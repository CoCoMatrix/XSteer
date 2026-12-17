"""Audit independent E2 starts, including the native controller and the local fixture."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from xsteer.evaluate import load_suite

from .adapter import RoboCasa365Adapter
from .execution_v2 import conditions
from .execution_v2_reference import plain


def digest(value):
    encoded = json.dumps(value, default=plain, sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def capture(adapter, entry, seed, layout):
    entry = entry.model_copy(update={"task_kwargs": {**entry.task_kwargs, "layout_seed": layout}})
    adapter.reset(entry, seed)
    state = adapter.get_state()
    env = adapter.env
    data = env.sim.data
    fixture = {
        "RC-E-Pour": lambda: data.body_xpos[env.obj_body_id["plate"]],
        "RC-E-Spatula": lambda: data.get_site_xpos("exec_food_goal"),
        "RC-E-Spout": lambda: env.cup_anchor,
        "RC-E-Straw": lambda: data.body_xpos[env.obj_body_id["glass_cup"]],
        "RC-E3": lambda: data.get_geom_xpos("rc_support_pad"),
        "RC-E-Slot": lambda: data.get_site_xpos("exec_slot"),
    }[entry.entry_id]().copy()
    return {
        "layout": layout,
        "fixture_xyz": fixture.tolist(),
        "parameter": adapter.task_parameters["value"],
        "task_success_at_reset": bool(env._check_success()),
        "physics_and_controller_sha256": digest(
            {
                k: state[k]
                for k in ("integration", "goals", "gripper", "parameters", "timestep", "cur_time")
            }
        ),
    }


def audit(entry, output):
    a = RoboCasa365Adapter()
    rows = []
    try:
        for seed, first, second in [(0, 0, 9), (1, 3, 7)]:
            triple = [capture(a, entry, seed, layout) for layout in (first, second, second)]
            one, without, with_history = triple
            displacement = np.linalg.norm(np.subtract(one["fixture_xyz"], without["fixture_xyz"]))
            same = without == with_history
            valid = (
                same
                and displacement > 0.0001
                and all(t["parameter"] == conditions(entry, seed, {})["value"] for t in triple)
                and not any(t["task_success_at_reset"] for t in triple)
            )
            rows.append(
                dict(
                    seed=seed,
                    e1=one,
                    e2_without=without,
                    e2_with=with_history,
                    target_displacement_m=displacement,
                    identical_branches=same,
                    passed=bool(valid),
                )
            )
    finally:
        if a.env:
            a.env.close()
    with output.open("x") as f:
        json.dump(rows, f, indent=2, default=plain)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("task")
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    task = next(e for e in load_suite("robocasa365", "iterate").entries if e.entry_id == args.task)
    audit(task, args.output)
