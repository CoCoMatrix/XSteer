"""Spatial instruction text, importable without Isaac (suite building runs on CPU).

Each function takes the start side ("left" / "right") and returns the mother's
training instruction with only the spatial reference added.
"""

from platforms.robodojo.tasks._spatial_order import validate_direction


def _other(side):
    return "right" if validate_direction(side) == "left" else "left"


def fill_pen_holder(side):
    return (
        "Hold the pen holder with one hand and place all pens into it with the other hand, "
        f"one pen at a time, starting with the {side}most pen and moving toward the "
        f"{_other(side)}. Then put the holder back down."
    )


def stack_bowls(side):
    return (
        f"Stack the three bowls together, starting from the {side}most bowl: leave it on the "
        "table as the base, nest the middle bowl into it, and then nest the "
        f"{_other(side)}most bowl on top."
    )


def put_bottles_into_dustbin(side):
    return (
        "Pick up the bottles and throw them into the dustbin one at a time, starting with the "
        f"{side}most bottle and moving toward the {_other(side)}, using handover when needed."
    )


def swap_T(side):
    return (
        "Pick up the two T-shaped blocks, swap their positions, and place them back with the "
        f"correct orientations. Move the {side} T-shaped block first."
    )


def make_toast(side):
    return (
        f"Pick up the two slices of bread at the {side} end of the bread shelf, place them into "
        "the toaster, and press the lever down."
    )
