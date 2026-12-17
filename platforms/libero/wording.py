"""Sentences for the official tasks of the standard track (simulator-free).

The standard entries carry no suite sentence, so the model would get the BDDL's own language,
which leaves out what the success checks require (same review as the 2026-11-27 dev wording,
suites/libero/dev.json uses the same phrases):
- On(object, object) needs the two centers within 3 cm horizontally.
- The wine rack's top region is a 2.2 cm strip: the bottle has to lie on the upper slanted
  shelf, neck up the slope.
- main_table_stove_front_region is an 8 cm square whose center is about 21 cm in front of the
  center of the stove's round burner (measured per seed: 20-22 cm). It is about 36 cm from the
  stove's body origin, but that origin sits at the knobs on the stove's back edge, 15 cm behind
  the burner, and the model can only see the stove, so the sentence uses the burner.
- "left" / "right" in the official sentences are image left / right (the agentview camera faces
  the robot): LIVING_ROOM_SCENE5's "left plate" is plate_1 on the robot's right-hand side, and
  LIVING_ROOM_SCENE6's plate_right_region is 10 cm (+-5 cm) to the robot's left of the plate.
- A drawer counts as closed only when pushed fully shut (default_close_ranges [0, 0.005]).
The other tasks (basket placements, bowl on the stove, book in the caddy) keep the official
sentence.
"""

SCENE5 = (
    "LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate_and_put_the_yellow_and_white_mug"
    "_on_the_right_plate"
)
SCENE6 = (
    "LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate_and_put_the_chocolate_pudding_to_the"
    "_right_of_the_plate"
)
CENTERED = "centered on it (its center within about 3 cm of the plate's center)"

STANDARD_INSTRUCTIONS = {
    "put_the_bowl_on_the_plate": f"Put the black bowl on the plate, {CENTERED}.",
    SCENE6: (
        f"Put the white mug on the plate, {CENTERED}, and put the chocolate pudding on the table "
        "on the robot's left-hand side of the plate, with its center about 10 cm from the "
        "plate's center (within about 5 cm)."
    ),
    "put_the_cream_cheese_in_the_bowl": (
        "Put the cream cheese in the middle of the black bowl (within about 3 cm of the bowl's "
        "center)."
    ),
    "put_the_wine_bottle_on_the_rack": (
        "Lay the wine bottle on the upper slanted shelf of the wine rack with its neck pointing "
        "up the slope."
    ),
    "KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it": (
        "Put the black bowl in the bottom drawer of the cabinet, then push the drawer completely "
        "shut."
    ),
    SCENE5: (
        "Put the white mug on the plate on the robot's right-hand side and the yellow and white "
        "mug on the plate on the robot's left-hand side, each mug centered on its plate (within "
        "about 3 cm of the plate's center)."
    ),
    "pick_up_the_black_bowl_from_table_center_and_place_it_on_the_plate": (
        f"Pick up the black bowl from the table center and place it on the plate, {CENTERED}."
    ),
    "pick_up_the_black_bowl_next_to_the_plate_and_place_it_on_the_plate": (
        f"Pick up the black bowl next to the plate and place it on the plate, {CENTERED}."
    ),
    "pick_up_the_black_bowl_next_to_the_ramekin_and_place_it_on_the_plate": (
        f"Pick up the black bowl next to the ramekin and place it on the plate, {CENTERED}."
    ),
    "push_the_plate_to_the_front_of_the_stove": (
        "Push the plate straight out from the stove toward the far edge of the table until the "
        "plate's center is about 21 cm in front of the center of the stove's round burner and in "
        "line with it (within about 4 cm)."
    ),
}


def standard_instruction(task):
    """The sentence for an official task in the standard suite, or None to keep the BDDL's."""
    return STANDARD_INSTRUCTIONS.get(task)
