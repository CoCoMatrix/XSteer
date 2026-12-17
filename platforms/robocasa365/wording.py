"""Instruction wording that states what the success check requires (simulator-free).

From the 2026-11-27 review of the first frontier-model round: placements that a person accepts
failed on requirements the instruction never stated, so the instructions now state them and
the success checks stay as they are.
- RoboCasa's placement checks also need the gripper at least 0.25 m from the object
  (``OU.gripper_obj_far``); nothing asked the robot to pull back after letting go.
- Official held-out (Novel) tasks have their own requirements (below), and two of them name the
  sampled instance only in the simulator's per-seed sentence.
"""

import re

OBJECT = re.compile(
    r"^(?:put|take|move|pick up|carry) the (?:[a-z]+ )*?"
    r"(mug|bowl|apple|spoon|plate|lobster|artichoke|pomegranate|apricot|radish)\b",
    re.IGNORECASE,
)


def retract(instruction, obj=None):
    """Append the gripper-distance requirement of RoboCasa's placement checks."""
    if obj is None:
        match = OBJECT.match(instruction)
        if match is None:
            raise ValueError(f"no placed object found in: {instruction!r}")
        obj = match.group(1).lower()
    text = instruction.strip().rstrip(".")
    return f"{text[0].upper()}{text[1:]}, then move the gripper at least 25 cm away from the {obj}."


RETRACT_SENTENCE = "Finally move the gripper at least 25 cm away from {}."

# Official Novel tasks: the simulator's sentence plus what its _check_success requires.
NOVEL_EXTRA = {
    "BreadSelection": RETRACT_SENTENCE.format("the croissant"),
    "CuttingToolSelection": RETRACT_SENTENCE.format("the cutting board"),
    "WashFruitColander": "",
}
NOVEL_REPLACE = {
    # mug and kettle each touching the tray within 70% of its radius; cabinet is_closed
    # (doors within half a degree); gripper 0.25 m from the mug
    "ArrangeTea": (
        "Pick the kettle from the counter and place it near the middle of the tray. Then pick "
        "the mug from the cabinet and place it near the middle of the tray. Then close the "
        "cabinet doors completely. Finally move the gripper at least 25 cm away from the mug."
    ),
    # a sausage counts on a plate only when it touches the plate itself
    "PortionHotDogs": (
        "Place one bun and one sausage from the bowl on each plate, with each sausage lying "
        "directly on the plate next to its bun, not on top of the bun. Finally move the gripper "
        "at least 25 cm away from all the buns and sausages."
    ),
}


def novel_instruction(task, sentence):
    """The per-episode sentence for an official Novel task."""
    if task in NOVEL_REPLACE:
        return NOVEL_REPLACE[task]
    extra = NOVEL_EXTRA.get(task, "")
    sentence = sentence.strip()
    return f"{sentence} {extra}".strip() if extra else sentence


# Official tasks of the standard track: the entries carry no sentence, so the simulator's
# per-seed one is used ("Pick the mug from the counter and place it in the cabinet."). Each of
# these checks OU.gripper_obj_far (0.25 m) on top of the placement, which the sentence omits.
STANDARD_RETRACT = {
    "PickPlaceCounterToCabinet",
    "PickPlaceDrawerToCounter",
    "PickPlaceCounterToStove",
    "PickPlaceSinkToCounter",
    "CoffeeSetupMug",
}


def standard_instruction(task, sentence, obj):
    """The per-episode sentence for an official task in the standard suite."""
    sentence = sentence.strip()
    if task in STANDARD_RETRACT and obj:
        return f"{sentence} {RETRACT_SENTENCE.format('the ' + obj)}"
    return sentence


# ----------------------------------------------------------------- Composition (per episode)
# The scene picks the cabinet and drawer, and they move with the seed (in the dev suite the
# cabinet is 0.8 m to the robot's right, or 1.1-1.6 m to its left, and in one layout the drawer
# is 1.5 m to the right), so "the cabinet" left the target unknown. The sentence names them by
# where they are from the robot's start pose, and states the thresholds of the checks: every
# cabinet door open to at least 90% (is_open), closed within half a degree (is_closed), the
# drawer out at least 95% of its travel, closed within 5%.


def where(lateral, landmark=""):
    """lateral: metres to the robot's left (+) or right (-) from its start pose."""
    if abs(lateral) < 0.35:
        return "directly in front of you"
    side = "left" if lateral > 0 else "right"
    return f"about {abs(lateral):.1f} m to your {side}{landmark}"


def cabinet_name(doors, upper, lateral, landmark="", already_open=False, not_above=""):
    kind = {1: "single-door", 2: "double-door"}.get(doors, "")
    level = "upper" if upper else "lower"
    name = f"the {kind} {level} cabinet".replace("  ", " ")
    if already_open:
        name += " whose doors are already open,"
    name += f" {where(lateral, landmark)}"
    if not_above:
        name += f" (not the {not_above} directly above you)"
    return name


def drawer_name(lateral, landmark=""):
    if abs(lateral) < 0.35:
        return "the top drawer directly in front of you"
    return f"the top drawer of the drawer stack {where(lateral, landmark)}"


def composition_instruction(order, cab=None, drawer=None, cab_doors=2, object_kind=None):
    """order: the task's event sequence; cab / drawer: names from cabinet_name / drawer_name."""
    doors = "both doors of" if cab_doors == 2 else "the door of"
    door_word = "doors" if cab_doors == 2 else "door"
    named = set()
    steps = []
    for event in order:
        if event == "drawer_open":
            steps.append(f"fully pull out {drawer if 'drawer' not in named else 'the drawer'}")
            named.add("drawer")
        elif event == "drawer_closed":
            steps.append("push the drawer completely closed")
        elif event == "cab_open":
            steps.append(f"fully open {doors} {cab if 'cab' not in named else 'the cabinet'}")
            named.add("cab")
        elif event == "cab_closed":
            steps.append(f"close the cabinet {door_word} completely")
        elif event == "water_on":
            steps.append("turn on the faucet")
        elif event == "water_off":
            steps.append("turn off the faucet")
        elif event == "placed" and object_kind == "mug":
            steps.append(
                f"put the mug inside {cab} and move the gripper at least 25 cm away from the mug"
            )
            named.add("cab")
        elif event == "placed":
            steps.append(
                "put the bowl from the sink in the tray on the counter and move the gripper "
                "at least 25 cm away from the bowl"
            )
        else:
            raise ValueError(event)
    text = ", then ".join(steps)
    text = text[0].upper() + text[1:] + "."
    final = {}
    for event in order:
        final[event.split("_")[0]] = event
    if final.get("drawer") == "drawer_open" and order[-1] != "drawer_open":
        text += " Leave the drawer open."
    if final.get("cab") == "cab_open" and order[-1] != "cab_open":
        text += " Leave the cabinet open."
    return text
