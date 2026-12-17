"""Track the full carried-tool envelope through one side of a fixed guard."""

from dataclasses import dataclass

import numpy as np


@dataclass
class SidePassage:
    sign: int
    low: np.ndarray
    high: np.ndarray
    active: bool = False
    failed: bool = False
    crossed: bool = False
    seen_tool: bool = False
    previous: dict | None = None

    def update(self, fact):
        self.failed |= bool(fact["collision"])
        if not self.active and fact["held"]:
            self.active = True
            self.failed |= fact["tool_bounds"][1][1] >= self.low[1]
        if self.active:
            for key in ("tool_bounds", "hand_bounds"):
                if key == "hand_bounds" and not fact["held"]:
                    continue
                bounds = np.asarray(fact[key])
                if self.previous is not None:
                    old = np.asarray(self.previous[key])
                    bounds = np.array(
                        [np.minimum(old[0], bounds[0]), np.maximum(old[1], bounds[1])]
                    )
                if bounds[0, 1] <= self.high[1] and bounds[1, 1] >= self.low[1]:
                    side_ok = (
                        bounds[1, 0] < self.low[0] - 0.005
                        if self.sign < 0
                        else bounds[0, 0] > self.high[0] + 0.005
                    )
                    self.failed |= not fact["held"] or not side_ok
                    self.seen_tool |= key == "tool_bounds"
            self.crossed |= bool(
                self.seen_tool
                and fact["held"]
                and fact["tool_bounds"][0][1] > self.high[1]
                and fact["hand_bounds"][0][1] > self.high[1]
            )
        self.failed = bool(self.failed)
        self.previous = fact
        return bool(self.crossed and not self.failed)
