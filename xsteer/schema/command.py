"""S2 -> S1 steering commands: three optional slots (text, canvas, reference)."""

from __future__ import annotations

from enum import Enum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from xsteer.conventions import MAX_TRACE_POINTS

Slot = Literal["text", "canvas", "reference"]
Arm = Literal["left", "right", "main"]  # keep in sync with xsteer.conventions.ARMS
Trigger = Literal["start", "interval", "release", "request", "timeout"]

# A coordinate on the frame the command refers to: x/(W-1) or y/(H-1), origin top-left.
Unit = Annotated[float, Field(ge=0.0, le=1.0)]
XY = tuple[Unit, Unit]


class TextLevel(str, Enum):
    TASK = "task"
    SUBTASK = "subtask"
    ATOMIC = "atomic"


class TextSlot(BaseModel):
    level: TextLevel
    content: str
    # L-rich uses "natural". Text-coordinate baselines use "lcoord" at training time.
    form: Literal["natural", "lcoord"] = "natural"


class CanvasSlot(BaseModel):
    """The g1 marks of one subtask (xsteer/primitives), on the frame that `camera`
    shows at SteerCommand.t. A mark that is absent is not drawn. S1 sees the frame from
    xsteer.primitives.canvas.canvas_jpeg, in training and in evaluation.
    """

    model_config = ConfigDict(extra="forbid")
    camera: str
    box: tuple[Unit, Unit, Unit, Unit] | None = None  # x0, y0, x1, y1 of the object to manipulate
    point: XY | None = None  # where the object ends up
    trace: list[Annotated[list[XY], Field(min_length=2, max_length=MAX_TRACE_POINTS)]] | None = (
        Field(default=None, min_length=1, max_length=2)
    )
    # where each acting hand first takes hold of the object (one per hand)
    contact: list[XY] | None = Field(default=None, min_length=1, max_length=2)

    @model_validator(mode="after")
    def _check(self) -> CanvasSlot:
        if all(m is None for m in (self.box, self.point, self.trace, self.contact)):
            raise ValueError("a canvas needs at least one mark")
        if self.box is not None and not (self.box[0] < self.box[2] and self.box[1] < self.box[3]):
            raise ValueError("box must be x0 < x1 and y0 < y1")
        return self


class ReferenceSlot(BaseModel):
    goal_image_uri: str | None = None
    # The goal image itself, an encoded image file (PNG or JPEG), so S1 needs no shared file
    # system with S2. It reaches S1 in the observation (steer.reference.goal_image) and is left
    # out of JSON dumps: result records and the history sent back to S2.
    goal_image: bytes | None = Field(default=None, exclude=True)
    demo_uri: str | None = None


class SteerCommand(BaseModel):
    t: int  # environment step at which the command is issued
    trigger: Trigger
    text: TextSlot | None = None
    canvas: CanvasSlot | None = None
    reference: ReferenceSlot | None = None

    @model_validator(mode="after")
    def _check(self) -> SteerCommand:
        if self.text is None and self.canvas is None and self.reference is None:
            raise ValueError("a command needs at least one slot")
        return self

    def slots(self) -> set[Slot]:
        used: set[Slot] = set()
        if self.text is not None:
            used.add("text")
        if self.canvas is not None:
            used.add("canvas")
        if self.reference is not None:
            used.add("reference")
        return used


class S1Capabilities(BaseModel):
    """What an S1 declares it can consume. S2 must only send declared slots."""

    accepts: set[Slot]
    text_levels: set[TextLevel] = Field(default_factory=lambda: set(TextLevel))

    def check(self, cmd: SteerCommand) -> None:
        extra = cmd.slots() - self.accepts
        if extra:
            raise ValueError(f"S1 does not accept slots: {sorted(extra)}")
        if cmd.text is not None and cmd.text.level not in self.text_levels:
            raise ValueError(f"S1 does not accept text level {cmd.text.level.value}")
