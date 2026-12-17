"""Success predicates, keyed by SuiteEntry.success_predicate (see platforms/_template/)."""

from __future__ import annotations

from collections.abc import Callable

from xsteer.platform import PrivilegedState
from xsteer.schema.suite import SuiteEntry


def native_success(state: PrivilegedState, entry: SuiteEntry) -> bool:
    return bool(state.extras["native_info"]["is_success"])


PREDICATES: dict[str, Callable[[PrivilegedState, SuiteEntry], bool]] = {
    "native_success": native_success,
}
