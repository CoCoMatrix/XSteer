"""Three native task segments per fixture; A/B change only their order."""

COMPOSITIONS = (
    (
        "RT-COMP-001",
        "desk",
        ("place_mouse_pad", "press_stapler", "place_phone_stand"),
        (
            "place the mouse in the center of its pad, turned so its long side points "
            "toward the robot",
            "press the stapler",
            "stand the phone in its stand",
        ),
    ),
    (
        "RT-COMP-002",
        "tableware",
        ("place_empty_cup", "turn_switch", "place_container_plate"),
        (
            "place the empty cup upright in the center of its coaster",
            "press the switch to its target position",
            "place the bowl in the center of the plate",
        ),
    ),
    (
        "RT-COMP-003",
        "handover",
        ("handover_block", "click_bell", "place_mouse_pad"),
        (
            "pick up the block with the left gripper, pass it to the right gripper, "
            "and stand it upright in the center of the blue platform, with the same end "
            "down as at the start",
            "press the bell",
            (
                "place the mouse in the center of its pad, turned so its long side "
                "points toward the robot"
            ),
        ),
    ),
    (
        "RT-COMP-004",
        "drawer",
        ("put_object_cabinet", "turn_switch", "place_container_plate"),
        (
            "open the drawer and put the Rubik's cube fully inside it",
            "press the switch to its target position",
            "place the bowl in the center of the plate",
        ),
    ),
)
ORDERS = {"A": (0, 1, 2), "B": (2, 1, 0)}
# Native actor attributes: subject, destination (None for momentary/joint actions).
ACTORS = {
    "place_mouse_pad": ("mouse", "target"),
    "press_stapler": ("stapler", None),
    "place_phone_stand": ("phone", "stand"),
    "place_empty_cup": ("cup", "coaster"),
    "turn_switch": ("switch", None),
    "place_container_plate": ("container", "plate"),
    "handover_block": ("box", "target_box"),
    "click_bell": ("bell", None),
    "put_object_cabinet": ("object", "cabinet"),
}
