"""CPU-only catalog of the Rebind conditions: trained habit, A/B bindings, instructions.

Imported by suite variants, predicates and tests; never imports Isaac.
Habit evidence is summarised per task in tasks/docs/<task>_rebind/README.md.
"""

from platforms.robodojo.tasks._rebind_order import is_derangement, validate_permutation

# --- cover_blocks -------------------------------------------------------------------
COVER_COLORS = ("red", "green", "blue")
COVER_TRAINED = COVER_COLORS  # fixed by the native reward and the only training instruction
COVER_ORDERS = {"a": ("green", "blue", "red"), "b": ("blue", "red", "green")}


def cover_instruction(order):
    a, b, c = validate_permutation(order, COVER_COLORS)
    return (
        "Cover the blocks from left to right, remember their colors, "
        f"then uncover them in the order: {a}, {b}, and {c}."
    )


# --- play_Xylophone (bbox_0 = leftmost key) ------------------------------------------
XYLO_KEYS = tuple(range(8))
XYLO_TRAINED = XYLO_KEYS
XYLO_ORDERS = {
    "right_to_left": tuple(reversed(XYLO_KEYS)),
    "middle_left_then_right": (3, 2, 1, 0, 4, 5, 6, 7),
}
XYLO_INSTRUCTIONS = {
    "right_to_left": "Pick up the mallet and strike all xylophone keys from right to left.",
    "middle_left_then_right": (
        "Pick up the mallet and strike all xylophone keys in this order: start at the fourth key "
        "from the left and strike leftward to the leftmost key, then strike from the fifth key "
        "rightward to the rightmost key."
    ),
}

# --- make_toast ----------------------------------------------------------------------
TOAST_TRAINED = ("bread>=1", "bread>=2", "lever_down")
TOAST_ORDERS = {
    "press_first": ("lever_down", "bread>=1", "bread>=2"),
    "press_between": ("bread>=1", "lever_down", "bread>=2"),
}
TOAST_INSTRUCTIONS = {
    "press_first": (
        "Press the lever of the toaster down first, then pick up two slices of bread "
        "and place them into the toaster."
    ),
    "press_between": (
        "Pick up one slice of bread and place it into the toaster, press the lever down, "
        "then pick up another slice of bread and place it into the toaster."
    ),
}

# --- store_laptop_and_headphones -------------------------------------------------------
STORE_TRAINED = ("headset_hung", "laptop_closed", "laptop_stored")
STORE_ORDERS = {
    "laptop_first": ("laptop_closed", "laptop_stored", "headset_hung"),
    "headphones_between": ("laptop_closed", "headset_hung", "laptop_stored"),
}
STORE_INSTRUCTIONS = {
    "laptop_first": (
        "Close the laptop, then place it into the vertical laptop stand, "
        "then hang the headphones on the headphone stand."
    ),
    "headphones_between": (
        "Close the laptop, then hang the headphones on the headphone stand, "
        "then place the laptop into the vertical laptop stand."
    ),
}

# --- organize_table (labels follow the native layout: garage = the figurine) -----------
TABLE_ITEMS = ("alarm", "garage", "mouse", "keyboard")
TABLE_TRAINED = TABLE_ITEMS
TABLE_ORDERS = {
    "a": ("mouse", "alarm", "keyboard", "garage"),
    "b": ("garage", "keyboard", "alarm", "mouse"),
}
TABLE_CLAUSES = {
    "alarm": "place the alarm clock on the drawer",
    "garage": "put the figurine on the stand",
    "mouse": "place the mouse on the mouse pad",
    "keyboard": "push the keyboard into the frame",
}


def table_instruction(order):
    a, b, c, d = (TABLE_CLAUSES[i] for i in validate_permutation(order, TABLE_ITEMS))
    return f"First {a}, then {b}, then {c}, and finally {d}."


# --- fasten_screws -----------------------------------------------------------------------
# movable-piece color -> fixed-piece color; involutions, so reading "screw"/"nut" either
# way names the same physical pairs.
SCREW_PAIRINGS = {
    "a": (("blue", "white"), ("white", "blue"), ("red", "red")),
    "b": (("white", "red"), ("red", "white"), ("blue", "blue")),
}


def screw_instruction(pairing):
    clauses = [f"the {a} screw into the {b} nut" for a, b in pairing]
    return "Insert and tighten " + ", ".join(clauses[:-1]) + f", and {clauses[-1]}."


def _self_check():
    assert all(is_derangement(o, COVER_TRAINED) for o in COVER_ORDERS.values())
    assert all(is_derangement(o, TABLE_TRAINED) for o in TABLE_ORDERS.values())
    for pairing in SCREW_PAIRINGS.values():
        mapping = dict(pairing)
        assert all(mapping[mapping[c]] == c for c in mapping)  # involution
        assert sum(a != b for a, b in pairing) == 2


_self_check()
