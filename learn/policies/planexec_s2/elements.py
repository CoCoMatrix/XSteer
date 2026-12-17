"""Subtask elements in the head view: what S2 infers, how they are checked and rendered.

Coordinates are kept as unit floats on the coordinate camera, x/(W-1) and y/(H-1) with the
origin top-left, the same convention as SteerCommand.canvas.
"""

from dataclasses import dataclass, field
from typing import Any

from xsteer.conventions import MAX_TRACE_POINTS
from xsteer.primitives.lcoord import lcoord_sentence

# Every element S2 can infer for a subtask, besides the subtask text itself.
COORD_ELEMENTS = ("box", "contact", "point", "trace")
ELEMENTS = (*COORD_ELEMENTS, "goal_image")
STAGES = ("pick", "place", "interact", "other")
ARMS = ("left", "right")
COORD_SPACES = ("pixel", "norm1000", "unit")

XY = tuple[float, float]


@dataclass
class Track:
    arm: str
    points: list[XY]


@dataclass
class SubtaskElements:
    """One subtask as S2 planned it. Coordinates refer to the frame of `t`."""

    subtask: str
    t: int
    stage: str = "other"
    object: str | None = None
    destination: str | None = None
    arm: str | None = None
    box: tuple[float, float, float, float] | None = None
    contact: XY | None = None
    point: XY | None = None
    traces: list[Track] = field(default_factory=list)
    use: list[str] = field(default_factory=list)  # elements S2 chose to send
    goal_image_uri: str | None = None
    issues: list[str] = field(default_factory=list)  # what validation dropped or fixed

    def to_json(self) -> dict[str, Any]:
        return {
            "subtask": self.subtask,
            "t": self.t,
            "stage": self.stage,
            "object": self.object,
            "destination": self.destination,
            "arm": self.arm,
            "box": self.box,
            "contact": self.contact,
            "point": self.point,
            "traces": [{"arm": tr.arm, "points": tr.points} for tr in self.traces],
            "use": self.use,
            "goal_image_uri": self.goal_image_uri,
            "issues": self.issues,
        }


# ------------------------------------------------------------------ coordinates


def to_unit(xy: Any, space: str, width: int, height: int) -> XY:
    x, y = (float(v) for v in xy)
    if space == "pixel":
        x, y = x / max(width - 1, 1), y / max(height - 1, 1)
    elif space == "norm1000":
        x, y = x / 1000.0, y / 1000.0
    elif space != "unit":
        raise ValueError(f"coord_space must be one of {COORD_SPACES}, not {space!r}")
    return min(max(x, 0.0), 1.0), min(max(y, 0.0), 1.0)


def to_pixel(xy: XY, width: int, height: int) -> XY:
    return xy[0] * (width - 1), xy[1] * (height - 1)


def coord_hint(space: str, width: int, height: int) -> str:
    if space == "pixel":
        return (
            f"pixel coordinates on the {width}x{height} image: x from 0 (left) to {width - 1}, "
            f"y from 0 (top) to {height - 1}"
        )
    if space == "norm1000":
        return "coordinates normalized to 0-1000: x from 0 (left) to 1000, y from 0 (top) to 1000"
    return "coordinates normalized to 0-1: x from 0 (left) to 1, y from 0 (top) to 1"


def _point(raw: Any, space: str, size: tuple[int, int]) -> XY | None:
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        return None
    try:
        return to_unit(raw, space, *size)
    except (TypeError, ValueError):
        return None


def _resample(points: list[XY], limit: int) -> list[XY]:
    """Keep both ends and spread the rest evenly when the model gave too many points."""
    if len(points) <= limit:
        return points
    step = (len(points) - 1) / (limit - 1)
    return [points[round(i * step)] for i in range(limit)]


def parse_elements(
    reply: dict[str, Any],
    *,
    t: int,
    space: str,
    size: tuple[int, int],
    wanted: set[str],
    arms: tuple[str, ...] = ARMS,
) -> SubtaskElements:
    """Build checked SubtaskElements from the model's JSON; bad parts are dropped and noted.

    `arms` are the robot's arm names (bench's ArmSpec names). With a single arm the reply names
    none: the arm, the contact and the one trace all belong to it."""
    single = len(arms) == 1
    subtask = str(reply.get("subtask") or "").strip()
    if not subtask:
        raise ValueError("reply has no subtask")
    issues: list[str] = []
    stage = str(reply.get("stage") or "other").strip().lower()
    if stage not in STAGES:
        issues.append(f"stage {stage!r} -> other")
        stage = "other"
    arm = arms[0] if single else reply.get("arm")
    arm = arm if arm in (*arms, "both") else None
    elements = SubtaskElements(
        subtask=subtask,
        t=t,
        stage=stage,
        object=(str(reply["object"]).strip() or None) if reply.get("object") else None,
        destination=(
            (str(reply["destination"]).strip() or None) if reply.get("destination") else None
        ),
        arm=arm,
        issues=issues,
    )
    if "box" in wanted and reply.get("box") is not None:
        raw = reply["box"]
        if isinstance(raw, (list, tuple)) and len(raw) == 4:
            a, b = _point(raw[:2], space, size), _point(raw[2:], space, size)
            if a and b:
                x0, x1 = sorted((a[0], b[0]))
                y0, y1 = sorted((a[1], b[1]))
                if x0 < x1 and y0 < y1:
                    elements.box = (x0, y0, x1, y1)
        if elements.box is None:
            issues.append(f"box dropped: {raw!r}")
    if "contact" in wanted and reply.get("contact") is not None:
        elements.contact = _point(reply["contact"], space, size)
        if elements.contact is None:
            issues.append(f"contact dropped: {reply['contact']!r}")
    if "point" in wanted and reply.get("point") is not None:
        elements.point = _point(reply["point"], space, size)
        if elements.point is None:
            issues.append(f"point dropped: {reply['point']!r}")
    if "trace" in wanted:
        for raw in reply.get("traces") or []:  # one per arm keeps it to at most len(arms)
            if not isinstance(raw, dict):
                issues.append(f"trace dropped: {raw!r}")
                continue
            track_arm = arms[0] if single else raw.get("arm")
            points = [_point(p, space, size) for p in (raw.get("points") or [])]
            points = [p for p in points if p is not None]
            if track_arm not in arms or len(points) < 2:
                issues.append(f"trace dropped: {raw!r}")
                continue
            if len(points) > MAX_TRACE_POINTS:
                issues.append(f"trace resampled from {len(points)} to {MAX_TRACE_POINTS} points")
                points = _resample(points, MAX_TRACE_POINTS)
            if any(tr.arm == track_arm for tr in elements.traces):
                issues.append(f"second {track_arm} trace dropped")
                continue
            elements.traces.append(Track(track_arm, points))
    return elements


def has(elements: SubtaskElements, name: str) -> bool:
    return {
        "box": elements.box is not None,
        "contact": elements.contact is not None,
        "point": elements.point is not None,
        "trace": bool(elements.traces),
        "goal_image": elements.goal_image_uri is not None,
    }[name]


# --------------------------------------------------------------------- L-coord text
# Sentence patterns follow xsteer/primitives/lcoord.py (the training-side builder), so S1 sees
# the wording it trained on.


def lcoord_text(el: SubtaskElements, use: set[str], size: tuple[int, int]) -> str | None:
    """The L-coord sentence for the used elements, or None when they give nothing to say.

    Written by bench's lcoord_sentence, the same function training uses on steer.json, so the
    words match; the subtask sentence only feeds the interact verb and place preposition.
    """

    def px(xy: XY) -> XY:
        return to_pixel(xy, *size)

    box = el.box if "box" in use else None
    sentence = lcoord_sentence(
        el.stage,
        size,
        object_label=el.object,
        destination_label=el.destination,
        instruction=el.subtask,
        box=None if box is None else (*px(box[:2]), *px(box[2:])),
        point=px(el.point) if "point" in use and el.point is not None else None,
        contacts=[(el.arm, px(el.contact))] if "contact" in use and el.contact else [],
        traces=[(tr.arm, [px(p) for p in tr.points]) for tr in el.traces] if "trace" in use else [],
    )
    return sentence or None


# ------------------------------------------------------------------------ canvas
# The canvas slot carries the coordinates; the evaluation loop draws them on the frame with
# xsteer.primitives.canvas.canvas_jpeg (the g1 drawing of the training overlay.jpg).
CANVAS_ELEMENTS = ("box", "point", "trace", "contact")


def canvas_slot(el: SubtaskElements, use: set[str], camera: str) -> dict[str, Any] | None:
    """SteerCommand.canvas for the used elements, or None when none of them is present.
    g1 draws no arm: the arm is the gripper a trace starts at. The contact is a red star."""
    slot: dict[str, Any] = {"camera": camera}
    if "box" in use and el.box is not None:
        slot["box"] = list(el.box)
    if "point" in use and el.point is not None:
        slot["point"] = list(el.point)
    if "trace" in use and el.traces:
        slot["trace"] = [[list(p) for p in tr.points] for tr in el.traces]
    if "contact" in use and el.contact is not None:
        slot["contact"] = [list(el.contact)]
    return slot if len(slot) > 1 else None
