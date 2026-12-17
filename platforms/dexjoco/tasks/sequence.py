"""Read-only sequence judgment from measured per-step button contacts."""

from dataclasses import dataclass, field


@dataclass
class ButtonSequence:
    password: tuple[int, ...]
    previous: set[int] = field(default_factory=set)
    entered: list[int] = field(default_factory=list)
    failure: str | None = None

    def update(self, pressed, *, held):
        pressed = set(pressed)
        rising = pressed - self.previous
        self.previous = pressed
        if self.failure:
            return
        if len(pressed) > 1:
            self.failure = "simultaneous_buttons"
            return
        if rising:
            if not held:
                self.failure = "button_without_grasp"
                return
            self.entered.extend(sorted(rising))
            if tuple(self.entered) != self.password[: len(self.entered)]:
                self.failure = "wrong_sequence"

    @property
    def complete(self):
        return self.failure is None and tuple(self.entered) == self.password
