"""Goal-independent insertion history for a held pen holder; no simulator imports."""

from copy import deepcopy
from itertools import pairwise

import numpy as np

PEN_TYPES = ("pen", "oil_pen")
REFERENCES = {
    "pen": "the pens used for ordinary writing",
    "oil_pen": "the pens used to highlight passages of text",
}


def quiet_relative_poses(samples, current, window_size):
    """Bound relative motion over 0.12 s, including the live query pose.

    Instantaneous contact-solver velocities can alternate while a grasped
    container and its contents stay still. Use measured relative poses instead:
    <= 3.6 mm total translation and <= 0.06 rad total rotation in the window.
    """
    if len(samples) < window_size:
        return False
    poses = np.asarray([*samples[-window_size:], current], dtype=float)
    if not np.isfinite(poses).all():
        return False
    if np.linalg.norm(np.ptp(poses[:, :3], axis=0)) > 0.0036:
        return False
    quaternions = poses[:, 3:]
    norms = np.linalg.norm(quaternions, axis=1)
    if np.any(norms < 1e-8):
        return False
    quaternions = quaternions / norms[:, None]
    return bool(np.min(np.abs(quaternions @ quaternions.T)) >= np.cos(0.06 / 2))


def validate_order(order):
    order = tuple(order)
    if len(order) != len(PEN_TYPES) or set(order) != set(PEN_TYPES):
        raise ValueError(f"category_order must be a permutation of {PEN_TYPES}")
    return order


def instruction(order):
    first, second = (REFERENCES[c] for c in validate_order(order))
    return (
        "First pick up the pen holder with one hand and keep holding it upright. "
        f"With the other hand, insert {first} first, then {second}, one pen at a time. "
        "Finish inserting and releasing every pen of the first type before inserting "
        "any pen of the second type. The order within each type is up to you. "
        "Put exposed writing tips downward; for capped pens and highlighters, keep "
        "the capped writing end upward and insert the plain barrel tail downward. "
        "Keep holding the holder until all four pens rest inside it. Finally put the "
        "filled holder upright on the table, release it, fully open both grippers, "
        "and return both arms to their initial poses."
    )


class InsertionHistory:
    """Observe physical samples; do not store the current goal in snapshots.

    A stable holding observation must precede the first insertion. A closed
    gripper briefly passing near a lifted holder is not enough. The same hand
    holds throughout filling; a sustained loss is remembered even if corrected.
    """

    def __init__(self, categories, stable_ticks):
        self.categories = dict(categories)
        if set(self.categories.values()) != set(PEN_TYPES) or stable_ticks < 1:
            raise ValueError("Expected both nonempty pen types and positive stable_ticks")
        self.stable_ticks = int(stable_ticks)
        self.tick = 0
        self.hold_candidate = None
        self.hold_ticks = 0
        self.holder_arm = None
        self.holder_ready_tick = None
        self.hold_lost_ticks = 0
        self.hold_violations = []
        self.arrivals = {}
        self.candidates = {}
        self.settled = set()
        self.events = []

    def update(self, arrivals, stable, holding_arm):
        arrivals, stable = set(arrivals), set(stable)
        if arrivals - self.categories.keys() or not stable <= arrivals:
            raise ValueError(
                "Insertion samples must reference known pens; stable is within arrivals"
            )
        if holding_arm not in (None, "left", "right"):
            raise ValueError("Unknown holding hand")
        self.tick += 1
        self.hold_ticks = self.hold_ticks + 1 if holding_arm == self.hold_candidate else 1
        self.hold_candidate = holding_arm
        if (
            self.holder_ready_tick is None
            and holding_arm is not None
            and self.hold_ticks >= self.stable_ticks
        ):
            self.holder_arm, self.holder_ready_tick = holding_arm, self.tick
        held = holding_arm is not None and holding_arm == self.holder_arm
        completed = {event["label"] for event in self.events}
        if self.holder_ready_tick is not None and completed != self.categories.keys():
            self.hold_lost_ticks = 0 if held else self.hold_lost_ticks + 1
            if self.hold_lost_ticks == self.stable_ticks:
                self.hold_violations.append(f"holder_released_before_filling:{self.tick}")
        next_arrivals = {}
        for label in arrivals:
            context = self.arrivals.get(label)
            if context is None:
                ready = self.holder_ready_tick is not None and self.holder_ready_tick < self.tick
                context = {"entered_tick": self.tick, "held_throughout": bool(held and ready)}
            context = dict(context)
            context["held_throughout"] &= held
            next_arrivals[label] = context
        self.arrivals = next_arrivals
        self.candidates = {label: self.candidates.get(label, 0) + 1 for label in stable}
        self.settled = {
            label for label, ticks in self.candidates.items() if ticks >= self.stable_ticks
        }
        for label in sorted(self.settled - completed):
            self.events.append({"label": label, "tick": self.tick, **self.arrivals[label]})

    def evaluate(self, order):
        order = validate_order(order)
        members = {
            c: {p for p, category in self.categories.items() if category == c} for c in order
        }
        completed = {e["label"]: e["tick"] for e in self.events}
        violations = list(self.hold_violations)
        chronological = sorted(self.events, key=lambda e: (e["entered_tick"], e["label"]))
        for previous, current in pairwise(chronological):
            if previous["tick"] >= current["entered_tick"]:
                violations.append(f"overlapping_insertions:{previous['label']}:{current['label']}")
        for event in self.events:
            category = self.categories[event["label"]]
            previous = set().union(*(members[c] for c in order[: order.index(category)]))
            if not event["held_throughout"]:
                violations.append(f"holder_not_held_for_insertion:{event['label']}")
            if any(
                label not in completed or completed[label] >= event["entered_tick"]
                for label in previous
            ):
                violations.append(f"out_of_order:{event['label']}")
        complete = {c: members[c] <= self.settled for c in order}
        valid = not violations
        return {
            "holder_picked_up": self.holder_ready_tick is not None,
            "holding_arm": self.holder_arm,
            "order_valid": valid,
            "violations": violations,
            "category_complete": complete,
            "inserted_labels": sorted(self.settled),
            "event_count": len(self.events),
            "filled_in_order": self.holder_ready_tick is not None
            and valid
            and all(complete.values()),
        }

    def snapshot(self):
        return deepcopy(vars(self))

    def restore(self, state):
        if state["categories"] != self.categories or state["stable_ticks"] != self.stable_ticks:
            raise ValueError("Insertion history belongs to a different scene or rule version")
        for key in vars(self):
            setattr(self, key, deepcopy(state[key]))
