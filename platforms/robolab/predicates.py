"""Reference-plan step predicates, keyed by PlanStep.predicate.

Every reference-plan step names one monitor event (spec.Step.key); it is true once logged.
"""

from __future__ import annotations


class _Events(dict):
    def __missing__(self, name: str):
        if not name.startswith("event:"):
            raise KeyError(name)
        key = name.removeprefix("event:")
        return lambda state, entry: state.extras.get("events", {}).get(key) is not None


PREDICATES = _Events()
