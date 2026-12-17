"""Simulator-free ordered event monitor. Earlier mistakes cannot be repaired by replay."""

from .composition_catalog import ORDERS


class HandoverMonitor:
    """Require an airborne source grip, shared grip, and receiver-only grip."""

    def __init__(self):
        self.phase = 0
        self.complete = False

    def observe(self, held, supported):
        if self.complete:
            return
        if supported:
            self.phase = 0
        elif self.phase == 0 and held == {"left"}:
            self.phase = 1
        elif self.phase == 1 and held == {"left", "right"}:
            self.phase = 2
        elif self.phase == 2 and held == {"right"}:
            self.complete = True
        elif not held:
            self.phase = 0

    def __eq__(self, other):
        return isinstance(other, HandoverMonitor) and vars(self) == vars(other)


class SequenceMonitor:
    def __init__(self, order):
        self.order = tuple(order)
        self.cursor = 0
        self.started = set()
        self.completed = []
        self.violation = None

    def observe(self, starts, finishes, step):
        if self.violation is not None:
            return
        expected = self.order[self.cursor] if self.cursor < len(self.order) else None
        for stage in sorted(set(starts) - self.started):
            self.started.add(stage)
            if stage != expected:
                self.violation = dict(step=step, expected=expected, actual=stage)
                return
        if expected is not None and expected in self.started and expected in finishes:
            self.completed.append(dict(stage=expected, step=step))
            self.cursor += 1

    def __eq__(self, other):
        return isinstance(other, SequenceMonitor) and vars(self) == vars(other)

    @property
    def success(self):
        return self.violation is None and self.cursor == len(self.order)


def monitors():
    return {condition: SequenceMonitor(order) for condition, order in ORDERS.items()}


def is_subsequence(candidate, training):
    iterator = iter(training)
    return all(any(token == item for item in iterator) for token in candidate)
