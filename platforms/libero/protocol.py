"""Formal evaluation protocol for LIBERO (applied when a suite version is frozen).

- Evaluated entries: every entry outside a counterfactual group and the first member of each
  group (its OOD condition "A"); the other members stay in the suite for development.
- 25 episodes per entry on seeds 0..24. A seed
  indexes the mother task's official init-state bank (50 states, as in LIBERO), so the episodes
  are its first 25 official initial states.
- Steps per episode: the official limit of the mother task's suite (600 for libero_spatial,
  libero_object and libero_goal, 700 for libero_10); Composition entries chain several
  subtasks and get 1000.
"""

from xsteer.schema.suite import Split
from xsteer.suite_builder import primary_entry_ids

TRIALS = 25
COMPOSITION_MAX_STEPS = 1000
SUITE_MAX_STEPS = {
    "libero_spatial": 600,
    "libero_object": 600,
    "libero_goal": 600,
    "libero_10": 700,
}

# Mother task -> official LIBERO suite, for the step limit. Checked against
# platforms/libero/annotation.TRAIN and each scene's source_suite (they agree).
SOURCE_SUITE = {
    "KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it": "libero_10",  # noqa: E501
    "LIVING_ROOM_SCENE1_put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket": "libero_10",  # noqa: E501
    "LIVING_ROOM_SCENE2_put_both_the_alphabet_soup_and_the_tomato_sauce_in_the_basket": "libero_10",
    "LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate_and_put_the_yellow_and_white_mug_on_the_right_plate": "libero_10",  # noqa: E501
    "LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate_and_put_the_chocolate_pudding_to_the_right_of_the_plate": "libero_10",  # noqa: E501
    "STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_back_compartment_of_the_caddy": "libero_10",
    "pick_up_the_alphabet_soup_and_place_it_in_the_basket": "libero_object",
    "pick_up_the_black_bowl_from_table_center_and_place_it_on_the_plate": "libero_spatial",
    "pick_up_the_black_bowl_next_to_the_plate_and_place_it_on_the_plate": "libero_spatial",
    "pick_up_the_black_bowl_next_to_the_ramekin_and_place_it_on_the_plate": "libero_spatial",
    "pick_up_the_butter_and_place_it_in_the_basket": "libero_object",
    "pick_up_the_chocolate_pudding_and_place_it_in_the_basket": "libero_object",
    "pick_up_the_cream_cheese_and_place_it_in_the_basket": "libero_object",
    "push_the_plate_to_the_front_of_the_stove": "libero_goal",
    "put_the_bowl_on_the_plate": "libero_goal",
    "put_the_bowl_on_the_stove": "libero_goal",
    "put_the_cream_cheese_in_the_bowl": "libero_goal",
    "put_the_wine_bottle_on_the_rack": "libero_goal",
}


def max_steps(entry):
    if entry.split is Split.COMPOSITION:
        return COMPOSITION_MAX_STEPS
    if entry.base_task not in SOURCE_SUITE:
        raise ValueError(f"{entry.entry_id}: no official suite recorded for {entry.base_task}")
    return SUITE_MAX_STEPS[SOURCE_SUITE[entry.base_task]]


def eval_spec(entry, entries):
    if entry.entry_id not in primary_entry_ids(entries):
        return None
    return {"eval_seeds": list(range(TRIALS)), "max_steps": max_steps(entry)}


def standard_spec(task):
    """The mother task itself (xsteer/standard.py): the same seeds, its official step limit."""
    return {"eval_seeds": list(range(TRIALS)), "max_steps": SUITE_MAX_STEPS[SOURCE_SUITE[task]]}
