"""Reference-plan diagnostics use the same task event history as native success."""

from .tasks.catalog import PROPOSALS, event_order, specification


def environment_success(state, entry):
    return bool(state.extras.get("environment_success", False))


PREDICATES = {"environment_success": environment_success}
for name, row in PROPOSALS.items():
    if row["split"] == "Composition":
        for event in event_order(specification(name), "A"):
            PREDICATES["sequence_" + event] = lambda state, entry, event=event: (
                event in state.extras.get("sequence_events", [])
            )
