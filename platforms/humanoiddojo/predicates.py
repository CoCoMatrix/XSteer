"""Reference-plan step predicates, keyed by PlanStep.predicate.

Variant steps name one monitor event (``event:<spec.Step.key>``), true once logged;
Standard entries use ``native:outcome``, the official OutcomeMonitor verdict.
"""

from __future__ import annotations

from xsteer.platform import PrivilegedState
from xsteer.schema.suite import SuiteEntry


def _native(state: PrivilegedState, entry: SuiteEntry) -> bool:
    return state.extras.get("native_status") == "SUCCESS"


class _Events(dict):
    def __missing__(self, name: str):
        if not name.startswith("event:"):
            raise KeyError(name)
        key = name.removeprefix("event:")
        return lambda state, entry: state.extras.get("events", {}).get(key) is not None


PREDICATES = _Events({"native:outcome": _native})
