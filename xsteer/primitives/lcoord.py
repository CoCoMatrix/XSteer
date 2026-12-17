"""Visual primitives as text: integer coordinates in [0, LCOORD_SCALE] and the L-coord sentence."""

from __future__ import annotations

import re

from xsteer.conventions import LCOORD_SCALE, MAX_TRACE_POINTS


def to_lcoord(uv: tuple[float, float], width: int, height: int) -> tuple[int, int]:
    """Pixel (u, v) -> integer text coordinates in [0, LCOORD_SCALE]."""
    u = min(max(uv[0] / max(width - 1, 1), 0.0), 1.0)
    v = min(max(uv[1] / max(height - 1, 1), 0.0), 1.0)
    return round(u * LCOORD_SCALE), round(v * LCOORD_SCALE)


def format_lcoord(uv: tuple[float, float], width: int, height: int) -> str:
    x, y = to_lcoord(uv, width, height)
    return f"[{x}, {y}]"


def format_lcoord_box(xyxy, width: int, height: int) -> str:
    """A drawn box as text: both corners, so text and canvas carry the same box."""
    x1, y1 = to_lcoord((xyxy[0], xyxy[1]), width, height)
    x2, y2 = to_lcoord((xyxy[2], xyxy[3]), width, height)
    return f"[{x1}, {y1}, {x2}, {y2}]"


def format_lcoord_path(points, width: int, height: int) -> str:
    """Every drawn trace point in order, with no resampling."""
    if not 2 <= len(points) <= MAX_TRACE_POINTS:
        raise ValueError(f"a trace has 2 to {MAX_TRACE_POINTS} points, got {len(points)}")
    return ", ".join(format_lcoord(point, width, height) for point in points)


def skill_words(skill):
    return re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z]|$)", skill)


_INTERACT_OPENERS = (
    re.compile(r"^(?:with|using)\s+[^,]+,\s*"),
    re.compile(
        r"^(?:with|using)\s+(?:(?:the|your)\s+)?(?:left|right|both)\s+"
        r"(?:arm|hand|gripper)s?\s+(?:to\s+)?"
    ),
    re.compile(r"^(?:use|direct|command)\s+[^,]+?\s+to\s+"),
    re.compile(r"^(?:(?:carefully|gently|slowly|firmly|lightly|quickly)\s+)+"),
)


_INTERACT_PHRASAL_VERBS = {("turn", "on"), ("turn", "off")}


_DESTINATION_PREFIXES = (
    "on top of ",
    "next to ",
    "onto ",
    "into ",
    "inside ",
    "under ",
    "beside ",
    "between ",
    "on ",
    "in ",
    "to ",
)


CONTACT_VERBS = {"pick": "grasp", "interact": "touch"}


def _noun(label):
    return re.sub(r"^(?:an?|the)\s+", "", label.strip(), flags=re.IGNORECASE)


def _interact_verb(instruction, skill=None):
    words = [w.lower() for w in skill_words(skill)] if skill else []
    if not words:
        text = instruction.strip().lower()
        for opener in _INTERACT_OPENERS:
            match = opener.match(text)
            if match and match.end() < len(text):
                text = text[match.end() :]
        words = re.findall(r"[a-z]+", text)
    if not words:
        return "touch"
    return " ".join(words[:2] if tuple(words[:2]) in _INTERACT_PHRASAL_VERBS else words[:1])


def _destination(label, instruction):
    destination, preposition = label.strip(), "on"
    for prefix in _DESTINATION_PREFIXES:
        if destination.lower().startswith(prefix):
            destination = destination[len(prefix) :]
            preposition = {"onto ": "on", "into ": "in", "to ": "on"}.get(prefix, prefix.strip())
            break
    else:
        if f" in the {_noun(destination).lower()}" in instruction.lower():
            preposition = "in"
    return preposition, _noun(destination)


def lcoord_sentence(
    stage,
    size,
    *,
    object_label=None,
    destination_label=None,
    instruction="",
    skill=None,
    box=None,
    point=None,
    contacts=(),
    traces=(),
):
    """The L-coord sentence of one subtask, or "" when its marks give nothing to say.

    stage: pick | place | interact (other stages only get contacts and traces).
    size: (width, height) of the frame the marks are on. Marks are in pixels of that frame:
    box (x0, y0, x1, y1), point (x, y), contacts [(arm, (x, y))], traces [(arm, [(x, y), ...])].
    Parts are joined with " and " in the order target, contact, trace. The arm of a single
    contact or trace is left out, as on the canvas (the trace starts at that gripper).
    """
    width, height = size
    target = ""
    obj = _noun(object_label) if object_label else None
    if stage == "pick" and box is not None and obj:
        target = f"pick up the {obj} at {format_lcoord_box(box, width, height)}"
    elif stage == "place" and (box is not None or point is not None):
        target = f"put the {obj}" if obj else "put it"
        if box is not None:
            target += f" at {format_lcoord_box(box, width, height)}"
        if destination_label:
            preposition, destination = _destination(destination_label, instruction)
            target += f" {preposition} the {destination}"
        if point is not None:
            preposition = "to" if box is not None and not destination_label else "at"
            target += f" {preposition} {format_lcoord(point, width, height)}"
    elif stage == "interact" and box is not None and obj:
        verb = _interact_verb(instruction, skill)
        target = f"{verb} the {obj} at {format_lcoord_box(box, width, height)}"

    contact = ""
    verb = CONTACT_VERBS.get(stage)
    if contacts and verb:
        thing = f"the {obj}" if obj else "it"
        if len(contacts) == 1:
            contact = f"{verb} {thing} at {format_lcoord(contacts[0][1], width, height)}"
        else:
            hands = " and ".join(
                f"with the {arm} hand at {format_lcoord(xy, width, height)}"
                for arm, xy in sorted(contacts, key=lambda c: c[0])
            )
            contact = f"{verb} {thing} {hands}"

    trace = " and ".join(
        f"move{f' the {arm} arm' if len(traces) == 2 else ''} along "
        f"{format_lcoord_path(points, width, height)}"
        for arm, points in sorted(traces, key=lambda t: t[0])
    )
    return " and ".join(part for part in (target, contact, trace) if part)


def lcoord_sentence_from_report(
    report,
    stage,
    *,
    object_label=None,
    destination_label=None,
    instruction="",
    skill=None,
    kinds=("box", "point", "trace", "contact"),
):
    """lcoord_sentence for the ok marks of a steer.json report (`kinds` picks which)."""

    def ok(kind):
        return kind in kinds and report.get(kind, {}).get("status") == "ok"

    return lcoord_sentence(
        stage,
        tuple(report["frame_size"]),
        object_label=object_label,
        destination_label=destination_label,
        instruction=instruction or report.get("instruction") or "",
        skill=skill,
        box=report["box"]["xyxy"] if ok("box") else None,
        point=report["point"]["xy"] if ok("point") else None,
        contacts=[(p.get("arm"), p["xy"]) for p in report["contact"]["points"]]
        if ok("contact")
        else (),
        traces=[
            (track.get("arm"), [entry["xy"] for entry in track["path"]])
            for track in report["trace"]["tracks"]
        ]
        if ok("trace")
        else (),
    )
