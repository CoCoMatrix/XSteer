"""Track native completion events in their required order."""


class OrderedEvents:
    prerequisites = {
        "drawer_closed": "drawer_open",
        "cab_closed": "cab_open",
        "water_off": "water_on",
    }

    def __init__(self, order):
        self.order = tuple(order)
        self.events = []
        self.failed = False
        self.baseline = set()

    @property
    def complete(self):
        return not self.failed and len(self.events) == len(self.order)

    def observe(self, active):
        if self.failed or self.complete:
            return
        self.baseline.intersection_update(active)
        eligible = {
            event
            for event in active - self.baseline - set(self.events)
            if event not in self.prerequisites or self.prerequisites[event] in self.events
        }
        if not eligible:
            return
        expected = self.order[len(self.events)]
        if eligible == {expected}:
            self.events.append(expected)
        else:
            self.failed = True

    def restore(self, state):
        self.events = list(state["events"])
        self.baseline = set(state["baseline"])
        self.failed = state["failed"] or tuple(self.events) != self.order[: len(self.events)]

    def snapshot(self):
        return dict(
            events=list(self.events),
            baseline=sorted(self.baseline),
            failed=self.failed,
        )
