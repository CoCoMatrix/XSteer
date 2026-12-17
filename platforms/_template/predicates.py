"""Reference-plan step predicates, keyed by PlanStep.predicate.

Each predicate takes the privileged state (already in xsteer.conventions) and the entry.
"""

from __future__ import annotations

from collections.abc import Callable

from xsteer.platform import PrivilegedState
from xsteer.schema.suite import SuiteEntry

# Example region in the world frame: (min xyz, max xyz).
CABINET = ((0.5, -0.2, 0.8), (0.9, 0.2, 1.2))


def _inside(pos, box) -> bool:
    lo, hi = box
    return all(lo[i] <= pos[i] <= hi[i] for i in range(3))


def _mug_in_cabinet(mug: str) -> Callable[[PrivilegedState, SuiteEntry], bool]:
    def predicate(state: PrivilegedState, entry: SuiteEntry) -> bool:
        return _inside(state.object_pose[mug][:3], CABINET)

    return predicate


def _grasped(state: PrivilegedState, entry: SuiteEntry) -> bool:
    # In this example the adapter exposes held object IDs in extras.
    return f"mug_{entry.task_kwargs['side']}" in state.extras.get("grasped", ())


PREDICATES: dict[str, Callable[[PrivilegedState, SuiteEntry], bool]] = {
    "grasped": _grasped,
    "left_mug_in_cabinet": _mug_in_cabinet("mug_left"),
    "right_mug_in_cabinet": _mug_in_cabinet("mug_right"),
}
