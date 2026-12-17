"""The adapter interface every platform implements (platforms/<name>/adapter.py)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from pydantic import BaseModel

from xsteer.schema.annotation import CameraModel, ObjectGT
from xsteer.schema.command import Arm
from xsteer.schema.suite import SuiteEntry


class Capabilities(BaseModel):
    object_gt: ObjectGT  # quality of object-side annotations from training data
    has_expert: bool  # scripted expert / planner available for solvability checks
    arms: list[Arm]
    cameras: list[str]


@dataclass
class PrivilegedState:
    """Simulator ground truth, already converted to xsteer.conventions."""

    t: int
    ee_pose: dict[str, np.ndarray]  # arm -> (7,) TCP pose in world, xyz + wxyz
    gripper: dict[str, float]  # arm -> opening in [0, 1]
    cameras: dict[str, CameraModel]
    object_pose: dict[str, np.ndarray] = field(default_factory=dict)  # id -> (7,)
    extras: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ResetObject:
    """Evidence for one movable task object in a settled simulator scene."""

    supported: bool  # rests on a workspace surface, possibly through another object
    linear_speed: float  # m/s
    angular_speed: float  # rad/s


def workspace_supported(contacts, workspace):
    """Find objects with a load-bearing contact chain to a workspace surface."""
    supported = set(workspace)
    while True:
        added = {obj for obj, support in contacts if support in supported} - supported
        if not added:
            return supported
        supported.update(added)


class PlatformAdapter(ABC):
    name: str
    capabilities: Capabilities
    # Upper bound on noop calls needed to cover the scoring window.
    success_window_steps = 0

    @abstractmethod
    def reset(self, entry: SuiteEntry, seed: int) -> dict[str, Any]:
        """Build the scene for (entry, seed) and return the first policy observation."""

    @abstractmethod
    def step(self, action: np.ndarray) -> dict[str, Any]:
        """Apply one action (or action chunk) and return the next policy observation."""

    @abstractmethod
    def noop_action(self) -> np.ndarray:
        """Return the action that keeps the robot still."""

    def success_window_elapsed(self, noop_steps: int) -> bool:
        """Check whether noops since reset covered the scoring window."""
        return noop_steps >= self.success_window_steps

    def reset_objects(self) -> dict[str, ResetObject]:
        """Read workspace support and speed for movable task objects after settling."""
        raise NotImplementedError(f"{self.name}: reset object evidence is required by check_task")

    def reset_issues(self) -> list[str]:
        """Report extra platform-specific problems with the settled scene."""
        return []

    def is_official_task(self, entry: SuiteEntry) -> bool:
        """Whether the entry builds an upstream task without a local subclass."""
        return False

    @abstractmethod
    def frame(self) -> np.ndarray:
        """Return the current main-camera RGB frame as an H×W×3 uint8 array."""

    @abstractmethod
    def privileged_state(self) -> PrivilegedState:
        """Ground truth for evaluation, reference plans and test-time conditions."""

    @abstractmethod
    def check_success(self, entry: SuiteEntry) -> dict[str, Any]:
        """Return {"success": bool, "rubric": {item: bool}}.

        Evaluate the task's native success unless ``entry.success_predicate`` is set.
        Dispatch an explicit predicate to platforms/<name>/predicates.py:PREDICATES.
        """

    def get_state(self) -> Any:
        """Capture an opaque simulator snapshot that remains valid across resets."""
        raise NotImplementedError(f"{self.name}: get_state not supported")

    def set_state(self, state: Any) -> None:
        """Restore a snapshot without changing the task selected by reset."""
        raise NotImplementedError(f"{self.name}: set_state not supported")

    def state_for_comparison(self, state: Any) -> Any:
        """Return snapshot data shared across counterfactual tasks, including all physics."""
        return state
