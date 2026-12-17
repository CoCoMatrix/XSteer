"""Sentences for LIBERO's standard (official) tasks (no simulator)."""

import json
from pathlib import Path

from platforms.libero.wording import STANDARD_INSTRUCTIONS, standard_instruction

SUITE = Path(__file__).resolve().parents[3] / "suites/libero/v1.0.json"


def test_every_sentence_belongs_to_a_standard_task():
    tasks = {e["task"] for e in json.loads(SUITE.read_text())["tracks"]["standard"]}
    assert set(STANDARD_INSTRUCTIONS) <= tasks
    assert standard_instruction("pick_up_the_butter_and_place_it_in_the_basket") is None


def test_sentences_state_the_checks():
    assert "within about 3 cm" in standard_instruction("put_the_bowl_on_the_plate")
    assert "neck pointing up the slope" in standard_instruction("put_the_wine_bottle_on_the_rack")
    scene5 = next(t for t in STANDARD_INSTRUCTIONS if t.startswith("LIVING_ROOM_SCENE5"))
    assert "white mug on the plate on the robot's right-hand side" in STANDARD_INSTRUCTIONS[scene5]


def test_plate_push_is_measured_from_the_burner():
    sentence = standard_instruction("push_the_plate_to_the_front_of_the_stove")
    assert "21 cm in front of the center of the stove's round burner" in sentence
    assert "36 cm" not in sentence
