"""Left/right spatial order shared by RoboDojo Spatial tasks; no simulator imports.

A Spatial A/B pair keeps the mother scene and the mother's native success. The
instruction only fixes a degree of freedom that varies in training: which side
to start from. This module records, per item, the first tick at which the
mother's own per-item check held for a short window, and judges that history
against the required side. The history is goal-independent, so the same
snapshot can be scored under A and under B.

Convention: "left" is the robot's left as seen from the head camera, which is
world -x in RoboDojo's ARX X5 layouts.
"""

from copy import deepcopy

DIRECTIONS = ("left", "right")


def validate_direction(direction):
    if direction not in DIRECTIONS:
        raise ValueError(f"start side must be one of {DIRECTIONS}, got {direction!r}")
    return direction


def side_order(xs, direction):
    """Labels ordered from the requested side; `xs` maps label -> initial world x."""
    validate_direction(direction)
    labels = sorted(xs, key=lambda k: (xs[k], k))
    return labels if direction == "left" else labels[::-1]


def extreme(xs, direction, count=1):
    """The `count` labels nearest the requested side."""
    return side_order(xs, direction)[:count]


class FirstDoneHistory:
    """First tick each item's mother check held for `stable_ticks` consecutive ticks."""

    def __init__(self, labels, stable_ticks):
        if stable_ticks < 1 or not labels:
            raise ValueError("Expected items and positive stable_ticks")
        self.labels = sorted(labels)
        self.stable_ticks = int(stable_ticks)
        self.tick = 0
        self.streak = {k: 0 for k in self.labels}
        self.done_tick = {}

    def update(self, done):
        done = set(done)
        if done - set(self.labels):
            raise ValueError(f"Unknown items: {sorted(done - set(self.labels))}")
        self.tick += 1
        for label in self.labels:
            self.streak[label] = self.streak[label] + 1 if label in done else 0
            if label not in self.done_tick and self.streak[label] >= self.stable_ticks:
                self.done_tick[label] = self.tick

    def evaluate(self, required, done_now=()):
        """`required` lists items in the order the instruction asks for.

        `done_now` are items whose mother check holds at the query itself. The
        mother's success latch can end the episode on the very tick the last
        item lands, before any persistence window could elapse, so an item that
        holds now and was not yet recorded counts as done now. This is a read:
        the history is not modified.
        """
        required = list(required)
        if sorted(required) != self.labels:
            raise ValueError("required order must list every tracked item once")
        done_tick = dict(self.done_tick)
        for label in sorted(set(done_now) - set(done_tick)):
            done_tick[label] = self.tick + 1
        violations = []
        for i, label in enumerate(required):
            if label not in done_tick:
                continue
            for earlier in required[:i]:
                if earlier not in done_tick or done_tick[earlier] >= done_tick[label]:
                    violations.append(f"{label}_before_{earlier}")
        return {
            "required_order": required,
            "done_tick": done_tick,
            "order_violations": violations,
            "order_ok": not violations and set(done_tick) == set(required),
        }

    def snapshot(self):
        return deepcopy(vars(self))

    def restore(self, state):
        if state["labels"] != self.labels or state["stable_ticks"] != self.stable_ticks:
            raise ValueError("Order history belongs to a different scene or rule version")
        for key in vars(self):
            setattr(self, key, deepcopy(state[key]))
