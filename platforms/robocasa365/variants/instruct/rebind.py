"""Paired destination bindings on identical initial scenes."""

from ._proposals import placement_entries


def build():
    return placement_entries(
        "rebind",
        {
            "robocasa_rebind_mug_cabinet_to_drawer": ("drawer", "cab"),
            "robocasa_rebind_bowl_cabinet_to_sink": ("sink", "cab"),
            "robocasa_rebind_plate_cabinet_to_microwave": ("microwave", "cab"),
            "robocasa_rebind_pan_stove_to_sink": ("sink", "stove"),
            "robocasa_rebind_mug_coffee_to_cabinet": ("cab", "coffee"),
        },
        accepted=True,
    )
