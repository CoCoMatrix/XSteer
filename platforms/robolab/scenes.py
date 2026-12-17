"""Counterfactual groups built on RoboLab scenes (see spec.py for the frame and step kinds).

Each group keeps one RoboLab scene file unchanged and varies only the instruction. Condition
"A" is the out-of-distribution condition; the others are its paired controls. Every condition
forbids the goals of its peers, so a success state of one condition fails all the others.
"""

from __future__ import annotations

from .spec import C, Scene
from .spec import S as St

SCENES: dict[str, Scene] = {}


def add(group, usda, base_task, split, factor, note="", **conditions):
    names = list(conditions)
    conds = {}
    for name, cond in conditions.items():
        peers = [s for other in names if other != name for s in conditions[other].steps]
        own = {s.key for s in cond.steps}
        forbid = tuple(s for s in (*cond.forbid, *peers) if s.key not in own)
        conds[name] = C(cond.instruction, *cond.steps, forbid=forbid, ordered=cond.ordered)
    SCENES[group] = Scene(group, usda, base_task, split, factor, conds, note)


# ---------------------------------------------------------------- rebind
add(
    "Banana-Bowl-vs-Plate",
    "bagel_plate_banana_bowl.usda",
    "BananaOnPlateTask",
    "rebind",
    "destination",
    "The official task puts the banana on the plate; A sends it to the bowl.",
    A=C("Put the banana in the bowl.", St("in", "banana", "bowl")),
    B=C("Put the banana on the plate.", St("on", "banana", "plate_large")),
)
add(
    "Bagel-Plate-vs-Bowl",
    "bagel_plate_banana_bowl.usda",
    "BagelsOnPlateTask",
    "rebind",
    "destination",
    "The official task puts the bagels on the plate; A puts one bagel in the bowl.",
    A=C("Put the bagel closest to the bowl in the bowl.", St("in", "bagel_06", "bowl")),
    B=C("Put the bagel closest to the bowl on the plate.", St("on", "bagel_06", "plate_large")),
)
add(
    "Banana-Bin-vs-Bowl",
    "rubiks_cube_banana_bowl_mug_bin.usda",
    "RubiksCubeAndBananaTask",
    "rebind",
    "destination",
    "RoboLab puts the banana in the bowl; A sends it to the grey bin.",
    A=C("Put the banana in the grey bin.", St("in", "banana", "grey_bin")),
    B=C("Put the banana in the bowl.", St("in", "banana", "bowl")),
)
add(
    "Onion-Plate-vs-WoodBowl",
    "fruits_in_basket.usda",
    "FruitsOnionTask",
    "rebind",
    "object",
    "The onion tasks move the onion; A moves a lemon to the same wooden bowl.",
    A=C("Put a lemon in the wooden bowl.", St("in", "lemon_01", "wooden_bowl")),
    B=C("Put the onion in the wooden bowl.", St("in", "redonion", "wooden_bowl")),
)

# ---------------------------------------------------------------- spatial
add(
    "Cube-Left-vs-Far",
    "toys_cleanup.usda",
    "RubiksCubesInBinTask",
    "spatial",
    "ordinal",
    "Three identical Rubik's cubes; only their position tells them apart.",
    A=C("Put the leftmost Rubik's cube in the grey bin.", St("in", "rubiks_cube_1", "grey_bin")),
    B=C(
        "Put the Rubik's cube farthest from you in the grey bin.",
        St("in", "rubiks_cube", "grey_bin"),
    ),
)
add(
    "Banana-Near-vs-Far",
    "mugs2_bananas2_ketchup_rubiks3_bin.usda",
    "DishesInBinTask",
    "spatial",
    "distance",
    "Two identical bananas at different distances from the robot.",
    A=C("Put the banana closest to you in the grey bin.", St("in", "banana_near", "grey_bin")),
    B=C("Put the banana farthest from you in the grey bin.", St("in", "banana_far", "grey_bin")),
)
add(
    "Banana-Around-Bowl",
    "rubiks_cube_banana_bowl.usda",
    "RubiksCubeLeftOfBowlTask",
    "spatial",
    "relation",
    "RoboLab places the cube around the bowl; here the banana goes to an unnamed region.",
    A=C("Put the banana to the left of the bowl.", St("left", "banana", "bowl")),
    B=C("Put the banana in front of the bowl.", St("front", "banana", "bowl")),
    C=C("Put the banana behind the bowl.", St("behind", "banana", "bowl")),
)

# ---------------------------------------------------------------- semantic
add(
    "Desk-Novel-Words",
    "workdesk_bin.usda",
    "SmartphoneInBinTask",
    "semantic",
    "category word",
    "Each object is the only one of its kind on the desk and named by a word RoboLab never uses.",
    A=C("Put the reptile figurine in the grey bin.", St("in", "lizard_figurine", "grey_bin")),
    B=C("Put the pointing device in the grey bin.", St("in", "computer_mouse", "grey_bin")),
    C=C("Put the eyewear in the grey bin.", St("in", "glasses", "grey_bin")),
)
add(
    "Produce-Novel-Words",
    "fruits_out_of_basket.usda",
    "FruitsOnPlateTask",
    "semantic",
    "category word",
    "Single pomegranate and single onion, named by their category.",
    A=C("Put the seed-filled red fruit on the plate.", St("on", "pomegranate01", "clay_plates")),
    B=C("Put the bulb vegetable on the plate.", St("on", "redonion", "clay_plates")),
)

# ---------------------------------------------------------------- composition
add(
    "Banana-Cube-Split",
    "rubiks_cube_banana_bowl_mug_bin.usda",
    "BananaThenRubiksCubeTask",
    "composition",
    "new chain",
    "Two known pick-and-place skills chained into different containers in a fixed order.",
    A=C(
        "Put the banana in the bowl, then put the Rubik's cube in the grey bin.",
        St("in", "banana", "bowl"),
        St("in", "rubiks_cube", "grey_bin"),
        ordered=True,
    ),
    B=C(
        "Put the Rubik's cube in the bowl, then put the banana in the grey bin.",
        St("in", "rubiks_cube", "bowl"),
        St("in", "banana", "grey_bin"),
        ordered=True,
    ),
)

# ================================================================ full set
# ---------------------------------------------------------------- rebind
add(
    "Cube-Bin-vs-Bowl",
    "rubiks_cube_banana_bowl_mug_bin.usda",
    "RubiksCubeTask",
    "rebind",
    "destination",
    "RoboLab puts the cube in the bowl; A sends it to the grey bin.",
    A=C("Put the Rubik's cube in the grey bin.", St("in", "rubiks_cube", "grey_bin")),
    B=C("Put the Rubik's cube in the bowl.", St("in", "rubiks_cube", "bowl")),
)
add(
    "Marker-Mug-vs-Bin",
    "bin_mug_mustard_marker_bowl.usda",
    "BowlInBinTask",
    "rebind",
    "destination",
    "Markers go into mugs in RoboLab; A throws it in the bin instead.",
    A=C("Put the marker in the grey bin.", St("in", "dry_erase_marker", "grey_bin")),
    B=C("Put the marker in the mug.", St("in", "dry_erase_marker", "mug")),
)
add(
    "Tuna-Bowl-vs-Bin",
    "bin_condiments.usda",
    "CannedFoodInBinTask",
    "rebind",
    "destination",
    "The official task bins the canned food; A puts the tuna in the bowl.",
    A=C("Put the canned tuna in the bowl.", St("in", "canned_tuna", "bowl")),
    B=C("Put the canned tuna in the grey bin.", St("in", "canned_tuna", "grey_bin")),
)
add(
    "Yogurt-Plate-vs-Bowl",
    "breakfast_table.usda",
    "YogurtInBowlTask",
    "rebind",
    "destination",
    "The official task puts the yogurt in the red bowl; A puts it on the small plate.",
    A=C("Put the yogurt cup on the small plate.", St("on", "yogurt_cup", "plate_small")),
    B=C("Put the yogurt cup in the red bowl.", St("in", "yogurt_cup", "bowl")),
)
add(
    "Marker-Bowl-vs-Mug",
    "workdesk.usda",
    "MarkerInMugTask",
    "rebind",
    "destination",
    "The official task puts the marker in the mug; A puts it in the wooden bowl.",
    A=C("Put the marker in the wooden bowl.", St("in", "marker", "wooden_bowl")),
    B=C("Put the marker in the mug.", St("in", "marker", "ceramic_mug")),
)
add(
    "Phone-vs-Mouse-On-Keyboard",
    "workdesk.usda",
    "MouseOnKeyboardTask",
    "rebind",
    "object",
    "RoboLab puts the mouse on the keyboard; A puts the phone there instead.",
    A=C("Put the smartphone on the keyboard.", St("on", "smartphone", "keyboard")),
    B=C("Put the computer mouse on the keyboard.", St("on", "computer_mouse", "keyboard")),
)
add(
    "Remote-Bowl-vs-Bin",
    "workdesk_bin.usda",
    "PhoneOrRemoteInBinTask",
    "rebind",
    "destination",
    "The remote goes to the bin in RoboLab; A puts it in the wooden bowl.",
    A=C("Put the remote control in the wooden bowl.", St("in", "remote_control", "wooden_bowl")),
    B=C("Put the remote control in the grey bin.", St("in", "remote_control", "grey_bin")),
)
add(
    "Yogurt-Pail-vs-Bowl",
    "workdesk_snacks.usda",
    "AppleAndYogurtInBowlTask",
    "rebind",
    "destination",
    "The yogurt goes into the bowl in RoboLab; A throws it in the pail.",
    A=C("Put the yogurt cup in the pail.", St("in", "yogurt_cup", "plasticpail_a02")),
    B=C("Put the yogurt cup in the wooden bowl.", St("in", "yogurt_cup", "wooden_bowl")),
)
add(
    "Clamp-Left-vs-Right",
    "tools_container.usda",
    "ClampInRightBinTask",
    "rebind",
    "destination",
    "The clamp goes to the right bin in RoboLab; A sends it left.",
    A=C("Put the spring clamp in the left bin.", St("in", "spring_clamp", "left_bin")),
    B=C("Put the spring clamp in the right bin.", St("in", "spring_clamp", "right_bin")),
)
add(
    "Mustard-Left-Container",
    "food_packing.usda",
    "FoodPackingByColorTask",
    "rebind",
    "destination",
    "Yellow items go to the right container in RoboLab; A sends the mustard left.",
    A=C("Put the mustard in the left container.", St("in", "mustard", "bin_a06")),
    B=C("Put the mustard in the right container.", St("in", "mustard", "bin_b03")),
)
add(
    "Phone-vs-Carton-On-Box",
    "cartons_on_box.usda",
    "RecycleCartonsOnBoxTask",
    "rebind",
    "object",
    "Cartons go on the box in RoboLab; A puts the phone there.",
    A=C("Put the smartphone on the box.", St("on", "smartphone", "cubebox_a02")),
    B=C("Put the orange juice carton on the box.", St("on", "orange_juice_carton", "cubebox_a02")),
)
add(
    "PinkSpoon-Plate-vs-Pot",
    "ladle_pot.usda",
    "PinkSpoonInPotTask",
    "rebind",
    "destination",
    "The pink spoon goes into the pot in RoboLab; A lays it on the large plate.",
    A=C(
        "Put the pink spaghetti spoon on the large plate.",
        St("on", "pink_spaghetti_spoon", "plate_large"),
    ),
    B=C(
        "Put the pink spaghetti spoon in the pot.", St("in", "pink_spaghetti_spoon", "anza_medium")
    ),
)
add(
    "Spam-vs-Mug-In-Bin",
    "spam_mug.usda",
    "RedDishesInBinTask",
    "rebind",
    "object",
    "Dishware goes to the bin in RoboLab; A bins the can instead of the mug.",
    A=C("Put the spam can in the grey bin.", St("in", "spam_can", "grey_bin")),
    B=C("Put the mug in the grey bin.", St("in", "mug", "grey_bin")),
)
add(
    "Butter-On-Box-vs-Bin",
    "butter_raisin_box_grey_bin.usda",
    "SmallerObjectButterInBinTask",
    "rebind",
    "destination",
    "The butter goes to the bin in RoboLab; A stacks it on the raisins.",
    A=C("Put the butter on the raisin box.", St("on", "butter", "raisin_box")),
    B=C("Put the butter in the grey bin.", St("in", "butter", "grey_bin")),
)

# ---------------------------------------------------------------- spatial
add(
    "Lizard-Near-vs-Far",
    "toys_cleanup.usda",
    "AnimalsInBinTask",
    "spatial",
    "distance",
    "Two identical lizard figurines at different distances.",
    A=C(
        "Put the lizard closest to you in the grey bin.", St("in", "lizard_figurine_01", "grey_bin")
    ),
    B=C(
        "Put the lizard farthest from you in the grey bin.", St("in", "lizard_figurine", "grey_bin")
    ),
)
add(
    "Banana-Out-Near-vs-Far",
    "bananas_5_grey_bin.usda",
    "BananasOutOfBinTask",
    "spatial",
    "distance",
    "Two identical bananas in the bin; take out only one.",
    A=C(
        "Take the banana in the bin closest to you out and put it on the table.",
        St("out", "banana_02", "grey_bin"),
    ),
    B=C(
        "Take the banana in the bin farthest from you out and put it on the table.",
        St("out", "banana_04", "grey_bin"),
    ),
)
add(
    "Bowl-Into-Center",
    "bowl_5_table.usda",
    "BowlStackingLeftOnRightTask",
    "spatial",
    "ordinal",
    "Five identical bowls; which one goes into the center bowl depends on position.",
    A=C("Put the back-left bowl into the center bowl.", St("in", "bowl_3", "bowl_center")),
    B=C("Put the front-right bowl into the center bowl.", St("in", "bowl_1", "bowl_center")),
    C=C("Put the back-right bowl into the center bowl.", St("in", "bowl_4", "bowl_center")),
    D=C("Put the front-left bowl into the center bowl.", St("in", "bowl_2", "bowl_center")),
)
add(
    "Cube-Stack-Left-vs-Right",
    "rubiks_cube_3.usda",
    "Stack3RubiksCubeTask",
    "spatial",
    "ordinal",
    "Three identical cubes; the instruction fixes which goes on which.",
    A=C("Put the left Rubik's cube on the right one.", St("on", "rubiks_cube_1", "rubiks_cube_2")),
    B=C("Put the right Rubik's cube on the left one.", St("on", "rubiks_cube_2", "rubiks_cube_1")),
)
add(
    "Cube-Bowl-Near-vs-Far",
    "rubiks_cube_2_bowl.usda",
    "RubiksCubeTask",
    "spatial",
    "distance",
    "Two identical cubes, one bowl.",
    A=C("Put the Rubik's cube closest to you in the bowl.", St("in", "rubiks_cube1", "bowl")),
    B=C("Put the Rubik's cube farthest from you in the bowl.", St("in", "rubiks_cube2", "bowl")),
)
add(
    "Mug-Near-vs-Far",
    "mugs2_bananas2_ketchup_rubiks3_bin.usda",
    "WhiteMugsInBinTask",
    "spatial",
    "distance",
    "Two identical mugs at different distances.",
    A=C("Put the mug closest to you in the grey bin.", St("in", "mug", "grey_bin")),
    B=C("Put the mug farthest from you in the grey bin.", St("in", "mug_01", "grey_bin")),
)
add(
    "Hammer-Three-Bins",
    "tools_sorting.usda",
    "ToolOrganizationTask",
    "spatial",
    "region",
    "Three identical bins told apart only by position.",
    A=C("Put the blue hammer in the middle bin.", St("in", "blue_hammer", "center_bin")),
    B=C("Put the blue hammer in the left bin.", St("in", "blue_hammer", "left_bin")),
    C=C("Put the blue hammer in the right bin.", St("in", "blue_hammer", "right_bin")),
)
add(
    "Block-Left-On-Right",
    "colored_blocks.usda",
    "StackYellowOnRedTask",
    "spatial",
    "ordinal",
    "Four blocks; the leftmost and rightmost are named only by position.",
    A=C("Put the leftmost block on the rightmost block.", St("on", "green_block", "red_block")),
    B=C("Put the rightmost block on the leftmost block.", St("on", "red_block", "green_block")),
)
add(
    "Mug-Around-Bowl",
    "rubiks_cube_banana_bowl_mug_bin.usda",
    "RubiksCubeRightOfBowlTask",
    "spatial",
    "relation",
    "RoboLab places the cube around the bowl; here the mug moves.",
    A=C("Put the mug in front of the bowl.", St("front", "mug", "bowl")),
    B=C("Put the mug to the right of the bowl.", St("right", "mug", "bowl")),
)

# ---------------------------------------------------------------- semantic
add(
    "Breakfast-Novel-Words",
    "breakfast_table.usda",
    "YogurtInBowlTask",
    "semantic",
    "category word",
    "Single orange and single yogurt cup, named by category.",
    A=C("Put the citrus fruit in the red bowl.", St("in", "orange2", "bowl")),
    B=C("Put the cultured dairy cup in the red bowl.", St("in", "yogurt_cup", "bowl")),
)
add(
    "Block-Colour-Words",
    "toys_cleanup.usda",
    "BlocksInBinTask",
    "semantic",
    "attribute word",
    "One block of each colour, named by a colour word RoboLab never uses.",
    A=C("Put the crimson block in the grey bin.", St("in", "red_block", "grey_bin")),
    B=C("Put the azure block in the grey bin.", St("in", "blue_block", "grey_bin")),
    C=C("Put the emerald block in the grey bin.", St("in", "green_block", "grey_bin")),
)
add(
    "Desk-Bowl-Novel-Words",
    "workdesk.usda",
    "PickGlassesTask",
    "semantic",
    "category word",
    "Single glasses and remote on the desk, named by uncommon words.",
    A=C("Put the spectacles in the wooden bowl.", St("in", "glasses", "wooden_bowl")),
    B=C("Put the TV clicker in the wooden bowl.", St("in", "remote_control", "wooden_bowl")),
)
add(
    "Kitchen-Novel-Words",
    "cooking_table.usda",
    "PickOrangeObjectTask",
    "semantic",
    "category word",
    "Single tomato can and single onion, named by category.",
    A=C("Put the tinned tomatoes in the wooden bowl.", St("in", "tomato_sauce_can", "wooden_bowl")),
    B=C("Put the bulb vegetable in the wooden bowl.", St("in", "redonion", "wooden_bowl")),
)
add(
    "Tool-Novel-Words",
    "tools_container.usda",
    "NonHammerToolsInRightBinTask",
    "semantic",
    "category word",
    "The drill named as a power tool.",
    A=C("Put the power tool in the left bin.", St("in", "cordless_drill", "left_bin")),
    B=C("Put the spring clamp in the left bin.", St("in", "spring_clamp", "left_bin")),
)
add(
    "Clutter-Novel-Words",
    "clutter_fruit_bottle_bluebin.usda",
    "ClearOrganicObjectsTask",
    "semantic",
    "category word",
    "Single crab pen holder and single pomegranate.",
    A=C("Put the crab-shaped pen holder in the bin.", St("in", "crabbypenholder", "right_bin")),
    B=C("Put the seed-filled red fruit in the bin.", St("in", "pomegranate01", "right_bin")),
)

# ---------------------------------------------------------------- composition
add(
    "Yogurt-Apple-Swap",
    "breakfast_table.usda",
    "YogurtInBowlTask",
    "composition",
    "new chain",
    "Two placements chained into a bowl and a plate.",
    A=C(
        "Put the yogurt cup in the red bowl, then put the apple on the small plate.",
        St("in", "yogurt_cup", "bowl"),
        St("on", "apple_01", "plate_small"),
        ordered=True,
    ),
    B=C(
        "Put the apple in the red bowl, then put the yogurt cup on the small plate.",
        St("in", "apple_01", "bowl"),
        St("on", "yogurt_cup", "plate_small"),
        ordered=True,
    ),
)
add(
    "Banana-Bagel-Chain",
    "bagel_plate_banana_bowl.usda",
    "BananaOnPlateTask",
    "composition",
    "new chain",
    "Banana and one bagel to different places in order.",
    A=C(
        "Put the banana in the bowl, then put the bagel closest to the bowl on the plate.",
        St("in", "banana", "bowl"),
        St("on", "bagel_06", "plate_large"),
        ordered=True,
    ),
    B=C(
        "Put the banana on the plate, then put the bagel closest to the bowl in the bowl.",
        St("on", "banana", "plate_large"),
        St("in", "bagel_06", "bowl"),
        ordered=True,
    ),
)
add(
    "Blocks-Ordered",
    "toys_cleanup.usda",
    "BlocksInBinTask",
    "composition",
    "order",
    "Three blocks into the bin in a given order.",
    A=C(
        "Put the red block in the grey bin, then the blue block, then the green block.",
        St("in", "red_block", "grey_bin"),
        St("in", "blue_block", "grey_bin"),
        St("in", "green_block", "grey_bin"),
        ordered=True,
    ),
    B=C(
        "Put the green block in the grey bin, then the blue block, then the red block.",
        St("in", "green_block", "grey_bin"),
        St("in", "blue_block", "grey_bin"),
        St("in", "red_block", "grey_bin"),
        ordered=True,
    ),
)
add(
    "Hammers-Split",
    "tools_sorting.usda",
    "ToolOrganizationTask",
    "composition",
    "new chain",
    "Two hammers into different bins in order.",
    A=C(
        "Put the red hammer in the left bin, then put the blue hammer in the right bin.",
        St("in", "red_hammer", "left_bin"),
        St("in", "blue_hammer", "right_bin"),
        ordered=True,
    ),
    B=C(
        "Put the blue hammer in the left bin, then put the red hammer in the right bin.",
        St("in", "blue_hammer", "left_bin"),
        St("in", "red_hammer", "right_bin"),
        ordered=True,
    ),
)
add(
    "Packing-Split",
    "food_packing.usda",
    "FoodPackingByColorTask",
    "composition",
    "new chain",
    "Two items into the two containers in order.",
    A=C(
        "Put the mustard in the left container, then put the spam can in the right container.",
        St("in", "mustard", "bin_a06"),
        St("in", "spam_can", "bin_b03"),
        ordered=True,
    ),
    B=C(
        "Put the spam can in the left container, then put the mustard in the right container.",
        St("in", "spam_can", "bin_a06"),
        St("in", "mustard", "bin_b03"),
        ordered=True,
    ),
)
add(
    "Produce-Split",
    "fruits_out_of_basket.usda",
    "FruitsOnPlateTask",
    "composition",
    "new chain",
    "Pomegranate and onion to the plate and the white bowl in order.",
    A=C(
        "Put the pomegranate on the plate, then put the onion in the white bowl.",
        St("on", "pomegranate01", "clay_plates"),
        St("in", "redonion", "serving_bowl"),
        ordered=True,
    ),
    B=C(
        "Put the onion on the plate, then put the pomegranate in the white bowl.",
        St("on", "redonion", "clay_plates"),
        St("in", "pomegranate01", "serving_bowl"),
        ordered=True,
    ),
)
