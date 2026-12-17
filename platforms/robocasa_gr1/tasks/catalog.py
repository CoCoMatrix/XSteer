"""Feishu proposal snapshot; importing this module does not import the simulator."""

import json
from pathlib import Path

_snapshot = json.loads(Path(__file__).with_name("proposals.json").read_text())
KEYS = [
    "name",
    "benchmark",
    "split",
    "count",
    "owner",
    "mother",
    "scene",
    "rationale",
    "instruction_a",
    "instruction_b",
    "success",
    "status",
]
PROPOSALS = {r[0]: dict(zip(KEYS, r, strict=True)) for r in _snapshot["tasks"]}
NOVEL_TASKS = {
    "PnPObjectsShelfToCounter": "ShelfToCounterSupported",
    "PnPObjectsTieredBasketToCounter": "TieredBasketToCounterSupported",
    "PnPObjectsShelfLevelToLevel": "ShelfLevelToLevelDistinct",
    "PnPObjectsTieredBasketLevelToLevel": "TieredBasketLevelToLevelDistinct",
}

NOVEL_HELDOUT = frozenset(
    name for name, row in PROPOSALS.items() if row["split"] == "Novel"
) | frozenset(NOVEL_TASKS.values())

SPATIAL = {
    "GR1_spatial_apples_lr": ("apple", "cutting_board", "bowl", 2, "lr"),
    "GR1_spatial_bananas_middle": ("banana", "tray", "basket", 3, "middle"),
    "GR1_spatial_oranges_front_back": ("orange", "plate", "pot", 2, "depth"),
    "GR1_spatial_carrots_lr": ("carrot", "placemat", "pan", 2, "lr"),
    "GR1_spatial_identical_bowls": ("apple", "tray", "bowl", 1, "bowls"),
    "GR1_spatial_unnamed_plate_region": ("apple", "cutting_board", "plate", 1, "region"),
}
OBJECTS = {
    "cup": "cup",
    "can": "can",
    "bottle": "bottled_water",
    "wine": "wine",
    "potato": "potato",
    "milk": "milk",
}
HOME = {
    "cup": "drawer",
    "can": "drawer",
    "bottle": "cabinet",
    "wine": "cabinet",
    "potato": "microwave",
    "milk": "microwave",
}


def specification(name):
    row = PROPOSALS[name]
    split = row["split"].lower()
    d = dict(name=name, split=split, mother=row["mother"])
    if split == "semantic":
        d.update(
            category=name.removeprefix("GR1_semantic_"),
            source="cutting_board",
            destination="bowl",
            count=2,
            mode="semantic",
        )
    elif split == "spatial":
        category, source, dest, count, mode = SPATIAL[name]
        d.update(category=category, source=source, destination=dest, count=count, mode=mode)
    elif split == "rebind":
        source, dest = name.removeprefix("GR1_rebind_PnP").split("_to_")
        obj = next(o for o in OBJECTS if source.lower().startswith(o))
        d.update(objects=[obj], destinations=[dest, HOME[obj]])
    elif split == "motion":
        obj, mode = name.removeprefix("GR1_motion_").split("_", 1)
        d.update(objects=[obj], destinations=[HOME[obj]], mode=mode)
    elif split == "composition":
        objects = name.removeprefix("GR1_composition_").split("_then_")
        d.update(objects=objects, destinations=list(dict.fromkeys(HOME[o] for o in objects)))
    return d


def event_order(spec, variant):
    objects = spec["objects"] if variant == "A" else list(reversed(spec["objects"]))
    return ["place_" + obj for obj in objects] + ["close_" + dest for dest in spec["destinations"]]


def event_requirements(spec, variant):
    first, second, *doors = event_order(spec, variant)
    requirements = {first: (), second: (first,)}
    for door in doors:
        destination = door.removeprefix("close_")
        requirements[door] = tuple(
            place for place in (first, second) if HOME[place.removeprefix("place_")] == destination
        )
    return requirements
