"""Goal-independent milestone history shared by the Rebind tasks (CPU only).

The history records what happened in the scene, never which order an entry asked
for. Each entry interprets the same history against its own required order, so a
trajectory solved for condition A and restored under condition B is judged by B.
"""

from copy import deepcopy


class MilestoneHistory:
    """First occurrences and rising edges of named boolean milestones."""

    def __init__(self):
        self.tick = 0
        self.first = {}
        self.edges = []
        self.active = []

    def update(self, active):
        active = set(active)
        self.tick += 1
        for name in sorted(active - set(self.active)):
            self.edges.append((self.tick, name))
            self.first.setdefault(name, self.tick)
        self.active = sorted(active)

    def first_order(self, order):
        """All milestones occurred, and their first occurrences are strictly increasing."""
        missing = [m for m in order if m not in self.first]
        violations = [
            f"out_of_order:{b}"
            for a, b in zip(order, order[1:], strict=False)
            if a in self.first and b in self.first and self.first[a] >= self.first[b]
        ]
        return {
            "order_valid": not missing and not violations,
            "missing": missing,
            "violations": violations,
        }

    def edge_subsequence(self, order):
        """The required milestones appear as rising edges in this order (extra edges allowed)."""
        matched, i = [], 0
        for tick, name in self.edges:
            if i < len(order) and name == order[i]:
                matched.append(tick)
                i += 1
        return {"order_valid": i == len(order), "matched": i, "required": len(order)}

    def snapshot(self):
        return deepcopy(vars(self))

    def restore(self, state):
        self.tick = int(state["tick"])
        self.first = {k: int(v) for k, v in state["first"].items()}
        self.edges = [(int(t), str(n)) for t, n in state["edges"]]
        self.active = list(state["active"])


def validate_permutation(order, items):
    order = tuple(order)
    if len(order) != len(items) or set(order) != set(items):
        raise ValueError(f"order must be a permutation of {tuple(items)}, got {order}")
    return order


def is_derangement(order, reference):
    return all(a != b for a, b in zip(order, reference, strict=True))
