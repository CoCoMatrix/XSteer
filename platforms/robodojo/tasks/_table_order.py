"""Semantic references and goal-independent organization history (CPU only)."""

from copy import deepcopy

import numpy as np

ITEMS = ("alarm", "garage", "mouse", "keyboard")
REFERENCES = {
    "alarm": "the device that tells the time and wakes you up",
    "garage": "the decorative figurine",
    "mouse": "the handheld device used to move the on-screen pointer",
    "keyboard": "the device with keys used to type text",
}
DESTINATIONS = {
    "alarm": "upright on top of the drawer cabinet",
    "garage": "upright at the center of the gray square stand",
    "mouse": "on its mouse pad, pointing toward the screen",
    "keyboard": "flat over its marked frame, with its keys facing up and aligned with the screen",
}
SUPPORTS = {"alarm": "drawer", "garage": "cube_cushion", "mouse": "mousemat"}


def validate_order(order):
    if len(order) != len(ITEMS) or set(order) != set(ITEMS):
        raise ValueError(f"item_order must be a permutation of {ITEMS}")
    return tuple(order)


def instruction(order):
    clauses = [
        f"{word}, place {REFERENCES[item]} {DESTINATIONS[item]}."
        for word, item in zip(
            ("First", "Next", "Then", "Finally"), validate_order(order), strict=True
        )
    ]
    return " ".join(clauses) + (
        " Release each item and let it rest in its target location before placing the next. "
        "Leave all four items in place, fully open both grippers, and return both arms "
        "to their initial poses."
    )


def position_is_still(samples, current, window):
    if len(samples) < window:
        return False
    values = np.asarray([*samples[-window:], current], dtype=float)
    return bool(np.isfinite(values).all() and np.linalg.norm(np.ptp(values, axis=0)) <= 0.002)


class OrganizationHistory:
    """First stable releases are immutable; target order is never stored."""

    def __init__(self):
        self.tick = 0
        self.arrived = {}
        self.events = {}

    def update(self, arrivals, stable):
        if not set(stable) <= set(arrivals) <= set(ITEMS):
            raise ValueError("Stable items must be among known arriving items")
        self.tick += 1
        self.arrived = {k: self.arrived.get(k, self.tick) for k in arrivals}
        for item in sorted(stable):
            self.events.setdefault(item, (self.arrived[item], self.tick))

    def evaluate(self, order):
        order = validate_order(order)
        violations = []
        for i, item in enumerate(order):
            if item in self.events and any(
                earlier not in self.events or self.events[earlier][1] >= self.events[item][0]
                for earlier in order[:i]
            ):
                violations.append(f"out_of_order:{item}")
        return {"order_valid": not violations, "violations": violations}

    def snapshot(self):
        return deepcopy(vars(self))

    def restore(self, state):
        self.tick, self.arrived, self.events = (
            deepcopy(state[k]) for k in ("tick", "arrived", "events")
        )
