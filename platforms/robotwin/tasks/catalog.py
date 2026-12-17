"""Frozen Semantic identities from the 2026-11-19 development plan."""

import json

from ..upstream import LOCK_PATH

UPSTREAM_COMMIT = json.loads(LOCK_PATH.read_text())["upstream_commit"]
ASSET_VERSION = "procedural-semantic-v1"
HELDOUT_TASKS = (
    "adjust_bottle",
    "grab_roller",
    "hanging_mug",
    "lift_pot",
    "open_laptop",
    "open_microwave",
    "dump_bin_bigbin",
    "rotate_qrcode",
    "shake_bottle",
    "shake_bottle_horizontally",
)
# Most native predicates also require both grippers open at the end; say so.
FINISH_OPEN = " Finish with both grippers fully open."
# ID, mother, actor attribute, new class word, instruction, family
TASKS = (
    (
        "RT-SEM-001",
        "handover_block",
        "box",
        "flashlight",
        "Pick up the flashlight with the left gripper, pass it to the right gripper, "
        "then stand it upright on its tail end (lens up) in the center of the blue "
        "platform and open the right gripper.",
        "handover",
    ),
    (
        "RT-SEM-002",
        "place_can_basket",
        "can",
        "lobster",
        "Put the lobster in the basket, then lift the basket off the table with the "
        "other arm, keeping the basket upright.",
        "basket-transfer",
    ),
    (
        "RT-SEM-003",
        "place_bread_skillet",
        "bread",
        "crab",
        "Lift the skillet with one arm and place the crab inside it with the other arm.",
        "skillet-transfer",
    ),
    (
        "RT-SEM-004",
        "move_stapler_pad",
        "stapler",
        "padlock",
        "Place the padlock flat in the center of the pad, turned so its shackle "
        "points straight away from or straight toward the robot." + FINISH_OPEN,
        "pick-place",
    ),
    (
        "RT-SEM-005",
        "move_can_pot",
        "can",
        "pepper_mill",
        "Move the pepper mill beside the pot, keeping it on its original side, "
        "and leave it upright on the table: level with the pot front to back "
        "(within about 3 cm) and no more than 20 cm from it." + FINISH_OPEN,
        "beside",
    ),
    (
        "RT-SEM-006",
        "place_object_basket",
        "object",
        "seashell",
        "Put the seashell in the basket and lift the basket off the table with the "
        "other arm, keeping the basket upright.",
        "basket-transfer",
    ),
)
ALIASES = {
    "flashlight": ["flashlight", "torch"],
    "lobster": ["lobster"],
    "crab": ["crab"],
    "padlock": ["padlock"],
    "pepper_mill": ["pepper mill", "pepper grinder"],
    "seashell": ["seashell", "sea shell", "conch"],
}
