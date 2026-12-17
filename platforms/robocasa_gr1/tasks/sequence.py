"""Record placement and closure events with instruction-defined prerequisites."""


class OrderedEvents:
    def __init__(self, requirements):
        self.requirements = requirements
        self.order = tuple(requirements)
        self.events = []
        self.failed = False
        self.previous = set()

    @property
    def complete(self):
        return not self.failed and len(self.events) == len(self.order)

    def observe(self, active):
        active = set(active)
        rising = active - self.previous - set(self.events)
        self.previous = active
        if self.failed or self.complete:
            return
        for event in rising:
            if not set(self.requirements[event]).issubset(self.events):
                self.failed = True
                return
        self.events.extend(event for event in self.order if event in rising)

    def restore(self, state):
        self.events = list(state["events"])
        self.previous = set(state["previous"])
        self.failed = state["failed"] or any(
            not set(self.requirements[event]).issubset(self.events[:i])
            for i, event in enumerate(self.events)
        )

    def snapshot(self):
        return dict(events=list(self.events), previous=sorted(self.previous), failed=self.failed)
