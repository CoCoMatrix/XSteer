"""Evaluator-side trial parameters. Sampling never consumes the scene RNG."""

import math

import numpy as np


def execution_params(code, condition, seed):
    if condition not in ("nominal", "changed"):
        raise ValueError(condition)
    rng = np.random.default_rng([int(seed), int(code[1:])])
    changed = condition == "changed"
    sign = rng.choice([-1, 1])
    if code == "E1":
        radius = rng.uniform(0.010, 0.016) if changed else 0
        angle = rng.uniform(0, 2 * math.pi)
        return {"mount_offset": [radius * math.cos(angle), radius * math.sin(angle)]}
    if code == "E2":
        return {"length_delta": float(sign * rng.uniform(0.045, 0.065)) if changed else 0.0}
    if code == "E3":
        return {"height_delta": float(sign * rng.uniform(0.025, 0.045)) if changed else 0.0}
    if code == "E4":
        return {"friction": (0.04 if sign < 0 else 0.14) if changed else 0.085}
    if code == "E9":
        return {
            "lowered_side": "left" if sign < 0 else "right",
            "handle_delta": float(rng.uniform(0.050, 0.060)) if changed else 0.0,
        }
    raise ValueError(code)
