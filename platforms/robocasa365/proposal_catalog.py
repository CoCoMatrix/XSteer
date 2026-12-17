"""RoboCasa365 Instruct proposal metadata shared by the catalog and tasks."""

import json
from pathlib import Path

PROPOSALS = {
    row["name"]: row for row in json.loads((Path(__file__).with_name("proposals.json")).read_text())
}

SEMANTIC_CATEGORIES = ("lobster", "artichoke", "pomegranate", "apricot", "radish")

COMPOSITION_BASE_TASKS = {
    "robocasa_composition_drawer_cabinet_close": "OpenDrawer",
    "robocasa_composition_cabinet_drawer_close": "OpenCabinet",
    "robocasa_composition_faucet_drawer_off": "TurnOnSinkFaucet",
    "robocasa_composition_mug_store_drawer": "PickPlaceCounterToCabinet",
    "robocasa_composition_sink_cabinet_faucet": "PickPlaceSinkToCounter",
}

COMPOSITION = {
    "robocasa_composition_drawer_cabinet_close": (
        ("drawer_open", "cab_open", "drawer_closed"),
        ("cab_open", "drawer_open", "drawer_closed"),
    ),
    "robocasa_composition_cabinet_drawer_close": (
        ("cab_open", "drawer_open", "cab_closed"),
        ("drawer_open", "cab_open", "cab_closed"),
    ),
    "robocasa_composition_faucet_drawer_off": (
        ("water_on", "drawer_open", "water_off"),
        ("drawer_open", "water_on", "water_off"),
    ),
    "robocasa_composition_mug_store_drawer": (
        ("placed", "drawer_open", "drawer_closed"),
        ("drawer_open", "placed", "drawer_closed"),
    ),
    "robocasa_composition_sink_cabinet_faucet": (
        ("placed", "cab_open", "water_on"),
        ("cab_open", "placed", "water_on"),
    ),
}
