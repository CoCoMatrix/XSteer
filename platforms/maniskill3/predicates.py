"""Reference-plan step predicates, keyed by PlanStep.predicate.

Every reference-plan step of a ManiSkill3 entry names one monitor event (the step's key in
spec.Step); the predicate is true once that event has been logged.
"""

from __future__ import annotations

from xsteer.platform import PrivilegedState
from xsteer.schema.suite import SuiteEntry


def _event_logged(state: PrivilegedState, entry: SuiteEntry, key: str) -> bool:
    return state.extras.get("events", {}).get(key) is not None


class _Events(dict):
    """Any ``event:<step key>`` predicate checks that the event was logged."""

    def __missing__(self, name: str):
        if not name.startswith("event:"):
            raise KeyError(name)
        key = name.removeprefix("event:")
        return lambda state, entry: _event_logged(state, entry, key)


PREDICATES = _Events()
