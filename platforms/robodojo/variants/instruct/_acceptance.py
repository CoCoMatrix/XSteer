"""Main-side acceptance for RoboDojo Instruct entries.

Accepted on 2026-11-23: check_task green on every registered seed, and a human read
each entry against its split definition in docs/instruct_design.md. The first
Composition batch failed the definition check and was removed; the cross-task
Composition chains (pour_liquid_into_cup + a second mother) were accepted the same day.
"""

from xsteer.schema.suite import Acceptance

ACCEPTED_SPLITS = frozenset({"semantic", "spatial", "rebind", "motion", "composition"})


def mark(entries):
    return [
        e.model_copy(update={"acceptance": Acceptance.ACCEPTED})
        if e.split.value in ACCEPTED_SPLITS
        else e
        for e in entries
    ]
