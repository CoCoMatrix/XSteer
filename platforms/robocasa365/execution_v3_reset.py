"""Compare complete model inputs and checkpointed state on an independent V3 reset."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from xsteer.evaluate import load_suite

from .adapter import RoboCasa365Adapter
from .execution_v2_layout import digest


def obs_hash(obs):
    h = hashlib.sha256()
    for key in sorted(obs):
        value = np.asarray(obs[key])
        h.update(repr((key, value.shape, value.dtype.str)).encode())
        h.update(value.tobytes())
    return h.hexdigest()


def validate(task, level, out):
    base = next(
        x for x in load_suite("robocasa365", "iterate").entries if x.entry_id == "RC-E-" + task
    )
    a = RoboCasa365Adapter()
    inputs = []
    try:
        for layout in (0, 9, 9):
            entry = base.model_copy(
                update={
                    "task_kwargs": {
                        **base.task_kwargs,
                        "layout_seed": layout,
                        "execution_level": level,
                    }
                }
            )
            obs = a.reset(entry, 0)
            state = a.get_state()
            inputs.append(
                dict(
                    layout=layout,
                    value=state["parameters"]["value"],
                    observation=obs_hash(obs),
                    integration=digest(state["integration"]),
                    goals=digest(state["goals"]),
                    gripper=digest(state["gripper"]),
                    events=digest(state.get("execution_events", {})),
                )
            )
        a.step(a.noop_action())
        a.set_state(state)
        branch = a._policy_obs(a.env._get_observations(force_update=True))
        restored = a.get_state()
        report = dict(
            task=task,
            level=level,
            instances=inputs,
            identical_branches=inputs[1] == inputs[2],
            layout_changed=inputs[0]["observation"] != inputs[1]["observation"]
            and inputs[0]["integration"] != inputs[1]["integration"],
            stable_parameter=len({i["value"] for i in inputs}) == 1,
            restored=dict(
                observations=obs_hash(branch) == inputs[2]["observation"],
                integration=np.array_equal(restored["integration"], state["integration"]),
                physics=np.array_equal(restored["physical"], state["physical"]),
                goals=digest(restored["goals"]) == inputs[2]["goals"],
                events=digest(restored.get("execution_events", {})) == inputs[2]["events"],
                gripper=digest(restored["gripper"]) == inputs[2]["gripper"],
            ),
        )
        if not report["restored"]["observations"]:
            report["changed_observations"] = {
                k: float(
                    np.max(np.abs(np.asarray(obs[k], dtype=float) - np.asarray(v, dtype=float)))
                )
                for k, v in branch.items()
                if not np.array_equal(obs[k], v)
            }
        with out.open("x") as f:
            json.dump(report, f, indent=2)
    finally:
        if a.env:
            a.env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task")
    p.add_argument("level", type=int)
    p.add_argument("out", type=Path)
    validate(**vars(p.parse_args()))
