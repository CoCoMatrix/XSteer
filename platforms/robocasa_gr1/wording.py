"""Direct-control wording that states what each GR1 success check requires (simulator-free).

Same rule as RoboCasa365 and RoboTwin (2026-11-27 review): the success checks stay as they
are and the instruction states every condition they test that a reader could not infer.
Measured against the checks (``tasks/placement.py``, ``tasks/fixtures.py``,
``tasks/motion.py``, upstream ``tabletop_pnp.py`` / ``tabletop_multi_pnp.py``):

- Placements (Semantic, Spatial, Novel) need the hands at least 0.25 m from the object
  (``any_gripper_obj_far`` / ``gripper_obj_far``) and, for container placements, from the
  container too; nothing asked the robot to pull back after letting go.
- Doors and drawers count as closed at 0.5% of their travel (``door <= 0.005``).
- Motion: any contact of the robot or an object with the obstacle fails the episode for good;
  the hand-restricted entries also fail once the other hand grasps the object.
- Composition: an object placed, or a door shut, before its turn fails the episode for good.
- Plate region: the apple's centre within 5 cm of the line through the two markers, and for
  B at most 12.5 cm left of the plate centre (about 8 cm past the left marker).
- Level-to-level: "level #2" is the upper level of the two-level shelf but the TOP level of
  the three-level basket (the apple starts on the middle one), measured per seed.

The entry instructions in ``suites/robocasa_gr1`` are not changed; the harness prefers the
adapter's ``episode_instruction``.
"""

from .tasks.catalog import SPATIAL

RETRACT = "then move both hands at least 25 cm away from {}."
CLOSED = "A door or drawer counts as closed only when it is completely shut."
ORDER = (
    "The order is checked: putting an object in, or shutting a door, before its turn fails "
    "the task even if you undo it."
)
OBSTACLE = "Neither your hands and arms nor the {obj} may touch the {obstacle} at any time."
MOTION = {
    "detour": OBSTACLE.format(obj="milk carton", obstacle="barrier"),
    "over_rail": OBSTACLE.format(obj="can", obstacle="rail"),
    "left_only": OBSTACLE.format(obj="potato", obstacle="brown panel beside it")
    + " Never grasp the potato with your right hand.",
    "right_only": OBSTACLE.format(obj="wine bottle", obstacle="brown panel beside it")
    + " Never grasp the wine bottle with your left hand.",
}

NOVEL = {
    "PutAllObjectsInBasket": (
        "Put all three objects into the basket, then move both hands at least 25 cm away "
        "from all three objects."
    ),
    "PutAllObjectsOnPlate": (
        "Put all three objects on the plate, then move both hands at least 25 cm away from "
        "all three objects."
    ),
    "ShelfToCounterSupported": (
        "Pick the tomato from the tiered shelf and place it on the counter, " + RETRACT
    ).format("the tomato"),
    "TieredBasketToCounterSupported": (
        "Pick the apple from the tiered basket and place it on the counter, " + RETRACT
    ).format("the apple"),
    "ShelfLevelToLevelDistinct": (
        "Pick the banana from the lower level of the two-level tiered shelf and place it on "
        "the upper level (level #2), " + RETRACT
    ).format("the banana and the shelf"),
    "TieredBasketLevelToLevelDistinct": (
        "Pick the apple from the tiered basket and place it on the highest of its three "
        "levels (the basket's level #2), " + RETRACT
    ).format("the apple and the basket"),
}

REGION = {
    "A": (
        "Place the apple on the plate between the two markers, with its centre within about "
        "5 cm of the line through the markers, "
    ),
    "B": (
        "Place the apple on the plate just to the left of the left marker (its centre at most "
        "about 8 cm left of that marker and within about 5 cm of the line through the "
        "markers), "
    ),
}


def _sentence(text):
    text = text.strip()
    return text if text.endswith(".") else text + "."


def _placement(entry):
    """Semantic and Spatial: object -> container, then retract from both."""
    name = entry.task
    variant = entry.task_kwargs.get("variant", "A")
    if name.startswith("GR1_semantic_"):
        obj = name.removeprefix("GR1_semantic_") if variant == "A" else "apple"
        container = "bowl"
    else:
        obj, _, container, _, mode = SPATIAL[name]
        if mode == "region":
            return REGION[variant] + RETRACT.format("the apple and the plate")
    text = entry.instruction.strip().rstrip(".")
    return f"{text}, " + RETRACT.format(f"the {obj} and the {container}")


def episode_instruction(entry):
    """The direct-control sentence for a GR1 dev entry."""
    split = entry.split.value
    if split in ("semantic", "spatial"):
        return _placement(entry)
    if split == "novel":
        return NOVEL[entry.task]
    text = _sentence(entry.instruction)
    if split == "motion":
        mode = entry.task.removeprefix("GR1_motion_").split("_", 1)[1]
        if mode in MOTION:
            text += " " + MOTION[mode]
    if split == "composition":
        text += " " + ORDER
    if split in ("rebind", "motion", "composition"):
        text += " " + CLOSED
    return text
