"""Strict temporal folding rule, independent of simulator and final placement."""

from dataclasses import dataclass


@dataclass
class FoldOrder:
    first: int
    initial_angles: tuple[float, float]
    start_delta: float = 0.05
    complete_angle: float = 1.1
    stable_steps: int = 5
    first_steps: int = 0
    first_completed: bool = False
    failed: bool = False

    def update(self, angles):
        second = 1 - self.first
        # Completion must precede second-arm motion, not occur in the same frame.
        if (
            not self.first_completed
            and angles[second] > self.initial_angles[second] + self.start_delta
        ):
            self.failed = True
        self.first_steps = self.first_steps + 1 if angles[self.first] > self.complete_angle else 0
        self.first_completed |= self.first_steps >= self.stable_steps
        return self.first_completed and not self.failed
