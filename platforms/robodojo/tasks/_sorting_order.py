"""Goal-independent placement history and pure ordering evaluation (no Isaac)."""

from copy import deepcopy

CATEGORIES = ("pen", "action_camera", "toy_car")
REFERENCES = {
    "pen": "the objects used for writing",
    "action_camera": "the objects used to take photographs",
    "toy_car": "the miniature road vehicles",
}


def validate_order(order):
    order = tuple(order)
    if len(order) != 3 or set(order) != set(CATEGORIES):
        raise ValueError(f"category_order must be a permutation of {CATEGORIES}")
    return order


def instruction(order):
    first, second, third = (REFERENCES[c] for c in validate_order(order))
    return (
        "Sort all objects by category into the three baskets, using a separate basket "
        f"for each category. First sort {first}, then {second}, and finally {third}. "
        "Finish placing and releasing every object of the current category before "
        "placing any object from a later category into a basket. You may choose which "
        "basket to use for each category, but keep that assignment consistent. "
        "Finally, fully open both grippers and return both arms to their initial poses."
    )


class PlacementHistory:
    """Record stable released placements; evaluate the same history under either goal.

    Simultaneous completion of one category and placement of a future category is
    a violation: the earlier category must have completed on a preceding tick.
    Repeated query calls cannot mutate progress. A later correction cannot erase
    an earlier out-of-order placement or category-to-basket reassignment.
    """

    def __init__(self, categories, stable_ticks):
        self.categories = dict(categories)
        if set(self.categories.values()) != set(CATEGORIES) or stable_ticks < 1:
            raise ValueError("Expected three nonempty categories and positive stable_ticks")
        self.stable_ticks = int(stable_ticks)
        self.tick = 0
        self.events = []
        self.candidates = {}
        self.current = {}
        self.settled = {}
        self.arrival_ticks = {}

    def update(self, placements, arrivals=None):
        arrivals = placements if arrivals is None else arrivals
        if set(placements) - self.categories.keys():
            raise ValueError("Unknown object in placement sample")
        if set(arrivals) - self.categories.keys():
            raise ValueError("Unknown object in arrival sample")
        self.tick += 1
        self.arrival_ticks = {
            label: self.arrival_ticks.get(label, (None, self.tick))
            if self.arrival_ticks.get(label, (None,))[0] == basket
            else (basket, self.tick)
            for label, basket in arrivals.items()
        }
        new_candidates, settled = {}, {}
        for label, basket in placements.items():
            if arrivals.get(label) != basket:
                raise ValueError("A stable placement must be present in the arrival sample")
            old_basket, ticks = self.candidates.get(label, (None, 0))
            ticks = ticks + 1 if old_basket == basket else 1
            new_candidates[label] = (basket, ticks)
            if ticks >= self.stable_ticks:
                settled[label] = basket
                if self.current.get(label) != basket:
                    self.events.append(
                        {
                            "tick": self.tick,
                            "entered_tick": self.arrival_ticks[label][1],
                            "label": label,
                            "basket": basket,
                        }
                    )
                    self.current[label] = basket
        self.candidates = new_candidates
        self.settled = settled

    def evaluate(self, order):
        order = validate_order(order)
        seen, completed_ticks, assignment, violations = {}, {}, {}, []
        by_tick = {}
        for event in self.events:
            by_tick.setdefault(event["tick"], []).append(event)
        members = {
            c: {label for label, category in self.categories.items() if c == category}
            for c in order
        }
        for tick, batch in sorted(by_tick.items()):
            for event in batch:
                label, basket = event["label"], event["basket"]
                category = self.categories[label]
                previous = set().union(*(members[c] for c in order[: order.index(category)]))
                if members[category] <= completed_ticks.keys():
                    violations.append(f"repeated_category_placement:{label}@{tick}")
                if any(
                    earlier not in completed_ticks
                    or completed_ticks[earlier] >= event["entered_tick"]
                    for earlier in previous
                ):
                    violations.append(f"out_of_order:{label}@{tick}")
                if category in assignment and assignment[category] != basket:
                    violations.append(f"changed_basket:{label}@{tick}")
                if any(c != category and b == basket for c, b in assignment.items()):
                    violations.append(f"mixed_categories:{label}@{tick}")
                assignment.setdefault(category, basket)
            for event in batch:
                seen[event["label"]] = event["basket"]
                completed_ticks.setdefault(event["label"], event["tick"])
        complete = {
            c: bool(c in assignment)
            and all(self.settled.get(label) == assignment[c] for label in members[c])
            for c in order
        }
        return {
            "order_valid": not violations,
            "violations": violations,
            "category_complete": complete,
            "category_to_basket": assignment,
            "placements": dict(self.settled),
            "event_count": len(self.events),
            "sorted_in_order": all(complete.values()) and not violations,
        }

    def snapshot(self):
        return deepcopy(vars(self))

    def restore(self, state):
        if state["categories"] != self.categories or state["stable_ticks"] != self.stable_ticks:
            raise ValueError("Placement history belongs to a different scene or rule version")
        for key in ("tick", "events", "candidates", "current", "settled", "arrival_ticks"):
            setattr(self, key, deepcopy(state[key]))
