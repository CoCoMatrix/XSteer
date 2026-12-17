"""Copy to platforms/<name>/adapter.py and fill in the simulator methods.

check_task instantiates the single PlatformAdapter subclass defined in this module
with no arguments.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from xsteer.platform import Capabilities, PlatformAdapter, PrivilegedState, ResetObject
from xsteer.schema.suite import SuiteEntry

from .predicates import PREDICATES
from .tasks.two_mugs import TwoMugs


class TemplateAdapter(PlatformAdapter):
    name = "_template"
    capabilities = Capabilities(
        object_gt="none", has_expert=False, arms=["main"], cameras=["front"]
    )
    task: TwoMugs

    def reset(self, entry: SuiteEntry, seed: int) -> dict[str, Any]:
        # Construct the registered task with entry.task and **entry.task_kwargs,
        # reset the simulator with seed, and return the first policy observation.
        raise NotImplementedError

    def step(self, action: np.ndarray) -> dict[str, Any]:
        raise NotImplementedError

    def noop_action(self) -> np.ndarray:
        raise NotImplementedError

    def frame(self) -> np.ndarray:
        raise NotImplementedError

    def privileged_state(self) -> PrivilegedState:
        raise NotImplementedError  # convert to xsteer.conventions (TCP, wxyz, OpenCV)

    def reset_objects(self) -> dict[str, ResetObject]:
        """Report support and speeds for movable task objects in the settled scene."""
        raise NotImplementedError

    def check_success(self, entry: SuiteEntry) -> dict[str, Any]:
        if entry.success_predicate is None:
            success = self.task.check_success()
        else:
            success = PREDICATES[entry.success_predicate](self.privileged_state(), entry)
        return {"success": success, "rubric": {}}

    def get_state(self) -> Any:
        raise NotImplementedError  # return a snapshot of the simulator, without task settings

    def set_state(self, state: Any) -> None:
        raise NotImplementedError  # restore the simulator while keeping the active task
