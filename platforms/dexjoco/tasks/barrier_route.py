"""Whole-envelope route checks for a barrier with an upper and negative-x passage."""

from dataclasses import dataclass

import numpy as np


@dataclass
class BarrierRoute:
    condition: str
    low: np.ndarray
    high: np.ndarray
    active: bool = False
    failed: bool = False
    crossed: bool = False
    seen_glass: bool = False
    previous: dict | None = None

    def channel(self, bounds):
        low, high = np.asarray(bounds)
        if high[0] < self.low[0] - 0.005:
            return "B"
        if low[0] >= self.low[0] and high[0] <= self.high[0] and low[2] > self.high[2] + 0.005:
            return "A"
        return None

    def update(self, fact):
        self.failed |= fact["collision"]
        if not self.active and fact["folded"] and fact["held"]:
            self.active = True
            self.failed |= fact["glass_bounds"][1][1] >= self.low[1]
        if self.active:
            for key in ("glass_bounds", "hand_bounds"):
                if key == "hand_bounds" and not fact["held"]:
                    continue
                bounds = np.asarray(fact[key])
                if self.previous is not None:
                    old = np.asarray(self.previous[key])
                    bounds = np.array(
                        [np.minimum(old[0], bounds[0]), np.maximum(old[1], bounds[1])]
                    )
                if bounds[0, 1] <= self.high[1] and bounds[1, 1] >= self.low[1]:
                    self.failed |= not fact["held"] or self.channel(bounds) != self.condition
                    self.seen_glass |= key == "glass_bounds"
            self.crossed |= bool(
                self.seen_glass
                and fact["held"]
                and fact["glass_bounds"][0][1] > self.high[1]
                and fact["hand_bounds"][0][1] > self.high[1]
            )
        self.failed = bool(self.failed)
        self.previous = fact
        return bool(self.crossed and not self.failed)
