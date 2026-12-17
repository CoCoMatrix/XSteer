"""Success predicates, keyed by SuiteEntry.success_predicate (see platforms/_template/)."""

from __future__ import annotations

from collections.abc import Callable

from xsteer.platform import PrivilegedState
from xsteer.schema.suite import SuiteEntry

PREDICATES: dict[str, Callable[[PrivilegedState, SuiteEntry], bool]] = {}


def semantic_success(state: PrivilegedState, entry: SuiteEntry) -> bool:
    return bool(state.extras.get("semantic_result", {}).get("success", False))


PREDICATES["semantic_success"] = semantic_success


def paired_success(state: PrivilegedState, entry: SuiteEntry) -> bool:
    condition = entry.task_kwargs["condition"]
    return bool(state.extras.get("paired_results", {}).get(condition, {}).get("success", False))


PREDICATES["paired_success"] = paired_success


def motion_success(state: PrivilegedState, entry: SuiteEntry) -> bool:
    return bool(state.extras.get("motion_result", {}).get("success", False))


PREDICATES["motion_success"] = motion_success


def composition_stage(state, entry, index):
    result = state.extras.get("paired_results", {}).get(entry.task_kwargs["condition"], {})
    return bool(result.get("rubric", {}).get(f"stage_{index}_complete", False))


for _stage_index in range(3):
    PREDICATES[f"composition_stage_{_stage_index}"] = lambda state, entry, index=_stage_index: (
        composition_stage(state, entry, index)
    )


def native_success(state: PrivilegedState, entry: SuiteEntry) -> bool:
    return bool(state.extras["native_success"])


PREDICATES["native_success"] = native_success
