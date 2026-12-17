"""Example task extension kept in the benchmark's platform package."""

from __future__ import annotations

from xsteer.platform import PlatformAdapter
from xsteer.schema.suite import SuiteEntry

# Stand-ins for the upstream task registry and base class.
TASK_REGISTRY = {}
CABINET_CENTER = (0.7, 0.0, 1.0)


class PickPlaceMugToCabinet:
    def __init__(self) -> None:
        self.mug_positions = {"mug_left": (0.3, 0.1, 0.9)}


class TwoMugs(PickPlaceMugToCabinet):
    """Mother task: PickPlaceMugToCabinet.
    What changed: Add an identical mug and choose the target with side.
    Success: The target reaches the cabinet and the other mug stays in place.
    """

    def __init__(self, side: str) -> None:
        super().__init__()
        self.mug_positions["mug_right"] = (0.3, -0.1, 0.9)
        self.start_positions = self.mug_positions.copy()
        self.target = f"mug_{side}"
        self.other = "mug_right" if side == "left" else "mug_left"

    def check_success(self) -> bool:
        return (
            self.mug_positions[self.target] == CABINET_CENTER
            and self.mug_positions[self.other] == self.start_positions[self.other]
        )


# In a real platform, register with the simulator's task registry here.
TASK_REGISTRY["TwoMugs"] = TwoMugs


def solve(adapter: PlatformAdapter, entry: SuiteEntry) -> None:
    # The stand-in's snapshot is a dict of mug positions. A real solver can also
    # drive the robot with step(), a planner, or replayed actions.
    positions = adapter.get_state().copy()
    positions[f"mug_{entry.task_kwargs['side']}"] = CABINET_CENTER
    adapter.set_state(positions)
