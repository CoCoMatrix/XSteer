"""Simulator-free task designs for Spatial and Rebind."""

from .catalog import FINISH_OPEN

SPATIAL = [
    (
        "place_empty_cup",
        "cup_selection",
        "Put the left empty cup upright in the center of the coaster and leave the "
        "other cup off the coaster." + FINISH_OPEN,
        "Put the right empty cup upright in the center of the coaster and leave the "
        "other cup off the coaster." + FINISH_OPEN,
    ),
    (
        "place_mouse_pad",
        "pad_selection",
        "Place the mouse in the center of the mat closer to the robot, turned so its "
        "long side points toward the robot." + FINISH_OPEN,
        "Place the mouse in the center of the mat farther from the robot, turned so "
        "its long side points toward the robot." + FINISH_OPEN,
    ),
    (
        "place_a2b_left",
        "front_back",
        "Put the toy car in front of the bell, on the side closer to the robot: in "
        "line with the bell (within about 5 cm to either side) and 8 to 20 cm from it."
        + FINISH_OPEN,
        "Put the toy car behind the bell, on the side farther from the robot: in line "
        "with the bell (within about 5 cm to either side) and 8 to 20 cm from it." + FINISH_OPEN,
    ),
    (
        "stack_blocks_two",
        "stack_beside",
        "Stack the green block squarely on top of the red block." + FINISH_OPEN,
        "Place the green block on the table directly to the left or right of the red "
        "block, level with it front to back, leaving a gap of about 4 cm between the "
        "blocks (do not let them touch)." + FINISH_OPEN,
    ),
]


# The two ranking mothers accept exactly one order: their native predicate requires
# block1.x < block2.x < block3.x, and the official description fixes it as left to
# right. The order is therefore not a degree of freedom that varies in training, so
# naming it is not a Spatial referent; asking for the opposite order is a binding
# contrary to the trained habit. Both families are Rebind: the reversed order is the
# cross condition, the official order is the seen control.
ORDER_REBIND = [
    (
        "blocks_ranking_rgb",
        "rgb_order",
        "Arrange red, green, then blue from left to right in one straight row: "
        "neighbouring blocks less than 13 cm apart center to center "
        "and lined up front to back within 3 cm." + FINISH_OPEN,
        "Arrange red, green, then blue from right to left in one straight row: "
        "neighbouring blocks less than 13 cm apart center to center "
        "and lined up front to back within 3 cm." + FINISH_OPEN,
    ),
    (
        "blocks_ranking_size",
        "size_order",
        "Arrange the blocks from large to small, left to right, in one straight row: "
        "neighbouring blocks less than 13 cm apart center to center "
        "and lined up front to back within 3 cm." + FINISH_OPEN,
        "Arrange the blocks from large to small, right to left, in one straight row: "
        "neighbouring blocks less than 13 cm apart center to center "
        "and lined up front to back within 3 cm." + FINISH_OPEN,
    ),
]


# Three fixtures, each tested under two seen controls and two cross bindings.
REBIND = [
    (
        "RB-P1",
        ["place_burger_fries", "place_cans_plasticbox"],
        "small rounded hamburg",
        "beige tray",
        "white can",
        "blue plasticbox",
    ),
    (
        "RB-P2",
        ["move_pillbottle_pad", "place_object_scale"],
        "white bottle with orange label",
        "pad",
        "white bell",
        "white electronicscale",
    ),
    (
        "RB-P3",
        ["place_container_plate", "put_bottles_dustbin"],
        "bowl",
        "plate",
        "yellow bottle",
        "black dustbin",
    ),
]
