"""Instruction wording that states what RoboCasa's success checks need (no simulator)."""

import pytest

from platforms.robocasa365.wording import (
    cabinet_name,
    composition_instruction,
    drawer_name,
    novel_instruction,
    retract,
    standard_instruction,
)
from xsteer.suite_builder import build_suite


def test_placements_ask_for_the_gripper_distance_the_check_needs():
    assert retract("Put the left mug in the cabinet.") == (
        "Put the left mug in the cabinet, then move the gripper at least 25 cm away from the mug."
    )
    assert retract("Take the nearer apple from the sink and put it on the plate").endswith(
        "away from the apple."
    )
    with pytest.raises(ValueError):
        retract("Turn on the faucet.")
    suite = build_suite("robocasa365", "dev")
    for entry in suite.entries:
        if entry.split.value in ("semantic", "spatial", "rebind", "motion"):
            assert "at least 25 cm away" in entry.instruction, entry.entry_id


def test_composition_names_the_scene_fixtures_and_thresholds():
    cab = cabinet_name(2, True, -0.76, not_above="single-door cabinet")
    assert cab == (
        "the double-door upper cabinet about 0.8 m to your right "
        "(not the single-door cabinet directly above you)"
    )
    drawer = drawer_name(0.02)
    text = composition_instruction(("cab_open", "drawer_open", "cab_closed"), cab, drawer, 2)
    assert text == (
        f"Fully open both doors of {cab}, then fully pull out {drawer}, then close the cabinet "
        "doors completely. Leave the drawer open."
    )
    one_door = composition_instruction(("drawer_open", "cab_open", "drawer_closed"), "X", "Y", 1)
    assert one_door == (
        "Fully pull out Y, then fully open the door of X, then push the drawer completely "
        "closed. Leave the cabinet open."
    )
    mug = composition_instruction(("placed", "drawer_open", "drawer_closed"), "X", "Y", 2, "mug")
    assert mug.startswith("Put the mug inside X and move the gripper at least 25 cm away")


def test_novel_sentences_keep_the_instance_and_add_the_checks():
    sentence = "Place the appropriate cutting tool for cutting the eggplant skin on the board."
    assert novel_instruction("CuttingToolSelection", sentence) == (
        sentence + " Finally move the gripper at least 25 cm away from the cutting board."
    )
    assert "directly on the plate" in novel_instruction("PortionHotDogs", "anything")
    assert novel_instruction("WashFruitColander", "Wash it.") == "Wash it."


def test_standard_sentences_add_the_gripper_distance():
    sentence = "Pick the whisk from the drawer and place it on the counter."
    assert standard_instruction("PickPlaceDrawerToCounter", sentence, "whisk") == (
        sentence + " Finally move the gripper at least 25 cm away from the whisk."
    )
    assert standard_instruction("StartCoffeeMachine", "Press it.", "mug") == "Press it."
