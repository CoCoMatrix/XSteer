"""Success predicates, keyed by SuiteEntry.success_predicate (see platforms/_template/)."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

from xsteer.platform import PrivilegedState
from xsteer.schema.suite import SuiteEntry

from .tasks.instruct_catalog import CANDIDATES, predicate_name


def selected_bowl_on_plate(state: PrivilegedState, entry: SuiteEntry) -> bool:
    return bool(state.extras["native_success"])


PREDICATES: dict[str, Callable[[PrivilegedState, SuiteEntry], bool]] = {
    "selected_bowl_on_plate": selected_bowl_on_plate
}


def instruct_goal(name: str, state: PrivilegedState, entry: SuiteEntry) -> bool:
    return bool(state.extras["instruct_goals"][name])


for scene in CANDIDATES.values():
    for spec in scene["conditions"].values():
        for goal in spec["goals"]:
            name = predicate_name(goal)
            PREDICATES[name] = partial(instruct_goal, name)
