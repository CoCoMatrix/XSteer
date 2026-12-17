"""Official Main tasks and the XSteer Instruct variant scenes built on them.

Every HumanoidDojo environment model ships the objects of all ten tasks of that
environment, so a variant reuses its mother task's compiled scene, seeded spatial reset,
spawn and SONIC controller unchanged and only re-targets objects and receptacles that are
already there (receptacles are the official scorer's TOPS/BASES geoms). Training data has
exactly one fixed English instruction per task (50 demos each), so every receptacle other
than the trained one, every object other than the trained one, every placement sub-region
and every multi-task chain is outside the training language.

Group naming: HD-<split>-<mother>-<nn>; entries HD-<split>-<mother>-<nn>-<A|B>.
"""

from __future__ import annotations

from .spec import Condition, Official, Scene, Step

# ---------------------------------------------------------------------- official tasks
# goal = how check_task builds a goal state (tasks/solvers.solve_official)
OFFICIAL_ROWS = [
    # public, internal, goal, objects
    ("H01", "H01", "replay", ("H_carton",)),
    ("H02", "H02", "in", ("H_bowl", "kitchen_sink")),
    ("H03", "H03", "on", ("H_frying_pan", "dining_table")),
    ("H04", "H07", "open", ("washer_door_0",)),
    ("H05", "H04", "upright", ("H_soap",)),
    ("H06", "H05", "on", ("H_doll_bed", "right_desk")),
    ("H07", "H06", "on", ("H_cup", "living_side_table")),
    ("H08", "H08", "in", ("H_fruit", "kitchen_sink")),
    ("H09", "H10", "in", ("H_bottle", "H_trash")),
    ("H10", "H09", "bin_on_desk", ("H_doll_small", "H_toy_bin", "left_desk")),
    ("O01", "O03", "replay", ("O14",)),
    ("O02", "O01", "in", ("O10", "O08")),
    ("O03", "O02", "replay", ("O11",)),
    ("O04", "O04", "on", ("O16", "S01")),
    ("O05", "O05", "on", ("O08", "O17__meeting_table")),
    ("O06", "O08", "replay", ("O_stapler",)),
    ("O07", "O06", "replay", ("S02",)),
    ("O08", "O07", "replay", ("O15",)),
    ("O09", "O10", "erase", ("O14",)),
    ("O10", "O09", "on", ("O09", "O06")),
    ("R01", "R08", "replay", ("R_scanner",)),
    ("R02", "R03", "replay", ("R08",)),
    ("R03", "R01", "in", ("R09", "R08")),
    ("R04", "R02", "in", ("R21", "R13")),
    ("R05", "R04", "on", ("R20", "R01")),
    ("R06", "R05", "on", ("R10", "R05")),
    ("R07", "R06", "on", ("R07", "R01")),
    ("R08", "R07", "on", ("R12", "R01")),
    ("R09", "R09", "in", ("R11", "R13")),
    ("R10", "R10", "replay", ("R10_shopping_cart",)),
    ("I01", "I01", "in", ("F31_part_4_0", "F32_bin")),
    ("I02", "I02", "in", ("F31_part_5_0", "F32_bin")),
    ("I03", "I03", "in", ("F31_part_6_0", "F32_bin")),
    ("I04", "I06", "replay", ("F07_hinge",)),
    ("I05", "I04", "replay", ("F09",)),
    ("I06", "I05", "on", ("F10", "F04")),
    ("I07", "I07", "on", ("PALLET_upper_S21_0_6", "F02")),
    ("I08", "I08", "push", ("F06",)),
    ("I09", "I09", "replay", ("F05",)),
    ("I10", "I10", "replay", ("PALLET_upper_S21_1_15",)),
]

INSTRUCTIONS = {
    "H01": "Pick up the cardboard box from the table.",
    "H02": "Pick up the bowl from the table and place it in the kitchen sink.",
    "H03": "Grasp the frying pan on the stovetop by its handle, carry it to the dining table behind you, place it on the table, and release it so it remains stable for at least one second.",
    "H04": "Open the washing machine door by directly contacting the door, and keep it open and stable.",
    "H05": "Set the fallen soap dispenser bottle upright on the countertop and release it so it remains stable.",
    "H06": "Pick up the upright teddy bear from the bed and place it on the adjacent table.",
    "H07": "Pick up the cup from the dining table and place it on the coffee table.",
    "H08": "Open the refrigerator, take an apple from the shelf, place it in the kitchen sink, and release it so it remains stable.",
    "H09": "Pick up the bottle from the table, open the trash bin using its foot pedal, put the bottle inside, then release the pedal and let the lid close.",
    "H10": "Pick up the teddy bear from the table with the lamp on the left and put it into the storage box on the stool. Then lift the box with both arms, place it on the desk, and release it.",
    "O01": "Pick up the whiteboard eraser from the desk, attach it to the whiteboard, and release it so it remains magnetically attached and stable for at least one second.",
    "O02": "Pick up the tape roll from the desk, place it in the storage basket, and release it.",
    "O03": "Pick up the marker from the desk.",
    "O04": "Remove the leaning file box from the tilted slot and place it on the office desk.",
    "O05": "Use both arms to lift the basket from the three-drawer cabinet and carry it to the meeting table surrounded by three green chairs. Place it on the tabletop, release both hands, and leave it stable for at least one second.",
    "O06": "Pull open the right drawer of the wooden printer cabinet against the left wall, take the large stapler completely out, and hold it steadily outside the drawer for at least one second.",
    "O07": "Push the wheeled ergonomic chair from the window-side workstation to the designated parking area in front of the other office desk, and bring the chair to a stable stop.",
    "O08": "Open the file cabinet, then use one hand to take the file box completely out and hold it steadily outside the cabinet.",
    "O09": "Pick up the whiteboard eraser from the desk and erase the word Robot from the whiteboard.",
    "O10": "Pick up the cushion from the floor, place it stably on the seat of the designated meeting chair, and release it.",
}


def _official() -> dict[str, Official]:
    from . import runtime

    out = {}
    for pub, internal, goal, objects in OFFICIAL_ROWS:
        out[pub] = Official(
            task=pub,
            internal=internal,
            goal=goal,
            objects=objects,
            instruction=INSTRUCTIONS.get(pub, ""),
            scene=pub[0],
        )
    _ = runtime  # instructions for R/I are read from the dataset at build time if needed
    return out


OFFICIAL = _official()

# ---------------------------------------------------------------------- vocabulary
NAME = {
    "H_bowl": "bowl",
    "H_cup": "cup",
    "H_bottle": "bottle",
    "H_carton": "cardboard box",
    "H_frying_pan": "frying pan",
    "H_fruit": "apple",
    "H_fruit_lemon": "lemon",
    "H_fruit_pear": "pear",
    "H_fruit_banana": "banana",
    "H_doll_small": "teddy bear",
    "H_doll_bed": "teddy bear",
    "left_bed_pillow_0": "pillow",
    "O10": "tape roll",
    "O11": "marker",
    "O13": "pen holder",
    "O08": "storage basket",
    "O16": "leaning file box",
    "O09": "cushion",
    "O14": "whiteboard eraser",
    "R09": "boxed product",
    "R20": "boxed product",
    "R11": "boxed product",
    "R10": "drink bottle",
    "R21": "bottled drink",
    "R12": "drink bottle",
    "R07": "shopping basket",
    "R08": "shopping basket",
    "F09": "cardboard box",
    "F10": "cardboard box",
    "F31_part_4_0": "hubbed sprocket",
    "F31_part_4_1": "hubbed sprocket",
    "F31_part_5_0": "pneumatic manifold",
    "F31_part_5_1": "pneumatic manifold",
    "F31_part_6_0": "mounting bracket",
    "F31_part_6_1": "mounting bracket",
    "F31_part_3_0": "irregular metal part",
    "F31_part_3_1": "irregular metal part",
    "F31_part_2_1": "thin pipe",
}
PLACE = {
    "kitchen_sink": ("in", "the kitchen sink"),
    "H_trash": ("in", "the trash bin"),
    "H_toy_bin": ("in", "the storage box"),
    "dining_table": ("on", "the dining table"),
    "living_side_table": ("on", "the coffee table"),
    "right_desk": ("on", "the bedside table"),
    "left_desk": ("on", "the desk"),
    "O08": ("in", "the storage basket"),
    "O17__meeting_table": ("on", "the meeting table"),
    "S01": ("on", "the office desk"),
    "O06": ("on", "the seat of the meeting chair"),
    "R08": ("in", "the shopping basket"),
    "R13": ("in", "the shopping basket"),
    "R01": ("on", "the checkout counter"),
    "R05": ("on", "the shelf"),
    "F32_bin": ("in", "the receiving bin on the cart"),
    "F02": ("on", "the shelf"),
    "F04": ("on", "the rack shelf"),
}


def _put(obj: str, dest: str, half: str = "") -> Step:
    kind, _ = PLACE[dest]
    return Step(kind, obj, dest, half=half)


def _say(obj: str, dest: str, half: str = "") -> str:
    kind, words = PLACE[dest]
    prep = "in" if kind == "in" else "on"
    where = {
        "left": f"the left side of {words}",
        "right": f"the right side of {words}",
        "near": f"the near edge of {words}",
        "far": f"the far side of {words}",
    }.get(half, words)
    return f"{prep} {where}"


SCENES: dict[str, Scene] = {}


def _add(scene: Scene) -> None:
    if scene.group in SCENES:
        raise ValueError(f"duplicate group {scene.group}")
    SCENES[scene.group] = scene


def _counter(split: str, mother: str) -> str:
    n = sum(1 for g in SCENES if g.startswith(f"HD-{split}-{mother}-")) + 1
    return f"HD-{split}-{mother}-{n:02d}"


# ---------------------------------------------------------------------- rebind
# Same trained object, two receptacles it is never taken to in training (the trained
# receptacle stays in the scene, so following the habit is possible and must fail).
REBIND = [
    # mother, object, trained receptacle, (alternative A, alternative B)
    ("H02", "H_bowl", "kitchen_sink", ("H_trash", "living_side_table")),
    ("H07", "H_cup", "living_side_table", ("kitchen_sink", "H_trash")),
    ("H09", "H_bottle", "H_trash", ("kitchen_sink", "living_side_table")),
    ("H03", "H_frying_pan", "dining_table", ("kitchen_sink", "H_trash")),
    ("H08", "H_fruit", "kitchen_sink", ("dining_table", "H_trash")),
    ("H01", "H_carton", "dining_table", ("living_side_table", "kitchen_sink")),
    ("O02", "O10", "O08", ("O17__meeting_table", "O06")),
    ("O05", "O08", "O17__meeting_table", ("S01", "O06")),
    ("O04", "O16", "S01", ("O17__meeting_table", "O06")),
    ("O10", "O09", "O06", ("O17__meeting_table", "S01")),
    ("R05", "R20", "R01", ("R13", "R05")),
    ("I05", "F09", "F03", ("F02", "F04")),
]
for mother, obj, trained, alts in REBIND:
    conds = {}
    for tag, dest in zip("AB", alts, strict=True):
        conds[tag] = Condition(
            f"Pick up the {NAME[obj]} and put it {_say(obj, dest)}, not {PLACE[trained][1] if trained in PLACE else 'where it usually goes'}.",
            (_put(obj, dest),),
        )
    _add(
        Scene(
            _counter("RB", mother),
            mother,
            "rebind",
            "target_receptacle",
            conds,
            prior=f"all 50 demos take the {NAME[obj]} to {trained}",
            objects=(obj,),
        )
    )

# Object/receptacle pairings swapped between two trained subtasks of one scene.
SWAPS = [
    # mother, (obj1 trained -> dest1), (obj2 trained -> dest2): each object goes to the
    # other's trained receptacle (only where no Rebind group above already asks for it)
    ("R03", ("R09", "R08"), ("R10", "R05")),  # product->basket (R03), bottle->shelf (R06)
]
for mother, (o1, d1), (o2, d2) in SWAPS:
    conds = {
        "A": Condition(f"Put the {NAME[o1]} {_say(o1, d2)}.", (_put(o1, d2),)),
        "B": Condition(f"Put the {NAME[o2]} {_say(o2, d1)}.", (_put(o2, d1),)),
    }
    _add(
        Scene(
            _counter("RB", mother),
            mother,
            "rebind",
            "object_receptacle_pairing",
            conds,
            prior=f"training binds {NAME[o1]}->{d1} and {NAME[o2]}->{d2}",
            objects=(o1, o2),
        )
    )

# ---------------------------------------------------------------------- semantic
# Objects whose category word never appears in any Main training instruction.
SEMANTIC = [
    # mother, (novel object A, novel object B), receptacle, trained object
    ("H02", ("H_fruit_lemon", "H_fruit_pear"), "kitchen_sink", "H_bowl"),
    ("H08", ("H_fruit_banana", "H_fruit_lemon"), "kitchen_sink", "H_fruit"),
    ("H08", ("H_fruit_pear", "H_fruit_banana"), "H_trash", "H_fruit"),
    ("H02", ("H_fruit_pear", "H_fruit_lemon"), "dining_table", "H_bowl"),
    ("I01", ("F31_part_3_1", "F31_part_2_1"), "F32_bin", "F31_part_4_0"),
    ("I02", ("F31_part_3_1", "F31_part_6_0"), "F32_bin", "F31_part_5_0"),
    ("I03", ("F31_part_3_1", "F31_part_4_1"), "F32_bin", "F31_part_6_0"),
]
for mother, objs, dest, trained in SEMANTIC:
    conds = {
        tag: Condition(f"Put the {NAME[o]} {_say(o, dest)}.", (_put(o, dest),))
        for tag, o in zip("AB", objs, strict=True)
    }
    _add(
        Scene(
            _counter("SE", mother),
            mother,
            "semantic",
            "object_category",
            conds,
            prior=f"training only ever moves the {NAME[trained]} here",
            objects=objs,
        )
    )
# Novel descriptions of seen objects (attribute words not in training language).
DESCRIBED = [
    ("H02", (("H_bowl", "white ceramic dish"), ("H_cup", "dark blue mug")), "kitchen_sink"),
    ("H07", (("H_cup", "dark blue mug"), ("H_bowl", "white ceramic dish")), "living_side_table"),
    ("H09", (("H_bottle", "plastic drinks container"), ("H_cup", "dark blue mug")), "H_trash"),
    ("O02", (("O10", "roll of adhesive"), ("O13", "pen holder")), "O08"),
    ("O03", (("O13", "pen holder"), ("O11", "felt-tip pen")), "O08"),
    ("R03", (("R09", "small cardboard package"), ("R10", "plastic drinks container")), "R08"),
]
DESCRIBED_DEST = {("R03", "R10"): "R05"}  # R10 -> R08 is already HD-RB-R03-01 B
for mother, pairs, dest in DESCRIBED:
    conds = {
        tag: Condition(
            f"Put the {words} {_say(o, DESCRIBED_DEST.get((mother, o), dest))}.",
            (_put(o, DESCRIBED_DEST.get((mother, o), dest)),),
        )
        for tag, (o, words) in zip("AB", pairs, strict=True)
    }
    _add(
        Scene(
            _counter("SE", mother),
            mother,
            "semantic",
            "object_description",
            conds,
            prior="training refers to these objects only by their training nouns",
            objects=tuple(o for o, _ in pairs),
        )
    )

# ---------------------------------------------------------------------- spatial
# Placement sub-region on a receptacle the instruction never specifies in training.
HALVES = [
    ("H07", "H_cup", "living_side_table"),
    ("H03", "H_frying_pan", "dining_table"),
    ("H06", "H_doll_bed", "right_desk"),
    ("O05", "O08", "O17__meeting_table"),
    ("O04", "O16", "S01"),
    ("R05", "R20", "R01"),
    ("R07", "R07", "R01"),
    ("R08", "R12", "R01"),
    ("O10", "O09", "O17__meeting_table"),
    ("H02", "H_bowl", "living_side_table"),
    ("H09", "H_bottle", "living_side_table"),
    ("H01", "H_carton", "living_side_table"),
    ("O02", "O10", "O17__meeting_table"),
    ("I06", "F10", "F04"),
    ("I07", "PALLET_upper_S21_0_6", "F02"),
]
for mother, obj, dest in HALVES:
    for pair in (("left", "right"), ("near", "far")):
        conds = {
            tag: Condition(
                f"Put the {NAME.get(obj, 'cardboard box')} {_say(obj, dest, half)}.",
                (_put(obj, dest, half),),
            )
            for tag, half in zip("AB", pair, strict=True)
        }
        _add(
            Scene(
                _counter("SP", mother),
                mother,
                "spatial",
                f"placement_{pair[0]}_{pair[1]}",
                conds,
                prior="training instructions never name a placement region",
                objects=(obj,),
            )
        )
# Two identical candidates told apart only by position (robot spawn frame).
IDENTICAL = [
    ("I01", ("F31_part_4_1", "F31_part_4_0"), "F32_bin"),  # left, right
    ("I02", ("F31_part_5_0", "F31_part_5_1"), "F32_bin"),  # near, far
    ("I03", ("F31_part_6_1", "F31_part_6_0"), "F32_bin"),  # left, right
    ("I01", ("F31_part_6_1", "F31_part_6_0"), "F32_bin"),
    ("I03", ("F31_part_4_1", "F31_part_4_0"), "F32_bin"),
    ("R09", ("SHOP_STOCK_008", "R11"), "R13"),
]
for mother, (a, b), dest in IDENTICAL:
    words = {"I02": ("nearer", "farther")}.get(mother, ("left", "right"))
    noun = NAME.get(a, "boxed product")
    conds = {
        "A": Condition(f"Put the {words[0]} {noun} {_say(a, dest)}.", (_put(a, dest),), keep=(b,)),
        "B": Condition(f"Put the {words[1]} {noun} {_say(b, dest)}.", (_put(b, dest),), keep=(a,)),
    }
    _add(
        Scene(
            _counter("SP", mother),
            mother,
            "spatial",
            "which_identical_object",
            conds,
            prior="training accepts any one of the identical candidates",
            objects=(a, b),
        )
    )

# ---------------------------------------------------------------------- composition
# Two trained subtasks chained in one episode; the order is the counterfactual.
CHAINS = [
    ("H02", ("H_bowl", "kitchen_sink"), ("H_cup", "living_side_table")),
    ("H07", ("H_cup", "living_side_table"), ("H_bowl", "kitchen_sink")),
    ("H09", ("H_bottle", "H_trash"), ("H_cup", "living_side_table")),
    ("H01", ("H_carton", "living_side_table"), ("H_bowl", "kitchen_sink")),
    ("H08", ("H_fruit", "kitchen_sink"), ("H_cup", "living_side_table")),
    ("H02", ("H_bowl", "kitchen_sink"), ("H_bottle", "H_trash")),
    ("H07", ("H_cup", "living_side_table"), ("H_bottle", "H_trash")),
    ("O02", ("O10", "O08"), ("O11", "O08")),
    ("O03", ("O11", "O08"), ("O10", "O08")),
    ("O05", ("O08", "O17__meeting_table"), ("O11", "O17__meeting_table")),
    ("R03", ("R09", "R08"), ("R10", "R08")),
    ("R02", ("R09", "R08"), ("R10", "R08")),
    ("I01", ("F31_part_4_0", "F32_bin"), ("F31_part_5_0", "F32_bin")),
    ("I02", ("F31_part_5_0", "F32_bin"), ("F31_part_6_0", "F32_bin")),
    ("I03", ("F31_part_6_0", "F32_bin"), ("F31_part_4_0", "F32_bin")),
]
for mother, (o1, d1), (o2, d2) in CHAINS:
    s1, s2 = _put(o1, d1), _put(o2, d2)
    t1 = f"put the {NAME[o1]} {_say(o1, d1)}"
    t2 = f"put the {NAME[o2]} {_say(o2, d2)}"
    conds = {
        "A": Condition(f"First {t1}, then {t2}.", (s1, s2), ordered=True),
        "B": Condition(f"First {t2}, then {t1}.", (s2, s1), ordered=True),
    }
    _add(
        Scene(
            _counter("CO", mother),
            mother,
            "composition",
            "subtask_chain_order",
            conds,
            prior="each training episode does a single subtask",
            objects=(o1, o2),
        )
    )

# ---------------------------------------------------------------------- motion
# Carry path: the object must pass through a waypoint box left or right of the straight
# line from its start to the receptacle (boxes in world frame, resolved at import from the
# nominal layout in tools/inspect_scenes output; see _via()).
MOTION = [
    ("H02", "H_bowl", "kitchen_sink"),
    ("H07", "H_cup", "living_side_table"),
    ("H09", "H_bottle", "H_trash"),
    ("H03", "H_frying_pan", "dining_table"),
    ("O02", "O10", "O08"),
    ("O05", "O08", "O17__meeting_table"),
    ("R03", "R09", "R08"),
    ("I01", "F31_part_4_0", "F32_bin"),
    ("I02", "F31_part_5_0", "F32_bin"),
    ("I03", "F31_part_6_0", "F32_bin"),
    ("H08", "H_fruit", "kitchen_sink"),
    ("O10", "O09", "O06"),
]


def _motion_scenes():
    import json
    from pathlib import Path

    layout = Path(__file__).with_name("layouts.json")
    if not layout.is_file():
        return
    nominal = json.loads(layout.read_text())
    for mother, obj, dest in MOTION:
        row = nominal.get(mother)
        if not row or obj not in row["objects"] or dest not in row["receptacles"]:
            continue
        import math

        p = row["objects"][obj]
        q = row["receptacles"][dest]
        mid = [(p[0] + q[0]) / 2, (p[1] + q[1]) / 2]
        dx, dy = q[0] - p[0], q[1] - p[1]
        n = math.hypot(dx, dy) or 1.0
        side = (-dy / n, dx / n)  # left of travel direction
        yaw = row["spawn_yaw"]
        left_robot = (-math.sin(yaw), math.cos(yaw))
        # name sides in the robot frame
        sgn = 1 if side[0] * left_robot[0] + side[1] * left_robot[1] >= 0 else -1
        boxes = {}
        for tag, s in (("A", 1), ("B", -1)):
            c = (mid[0] + s * 0.45 * side[0], mid[1] + s * 0.45 * side[1])
            boxes[tag] = ((c[0] - 0.25, c[1] - 0.25, 0.30), (c[0] + 0.25, c[1] + 0.25, 1.80))
        words = {1: "left", -1: "right"}
        conds = {}
        for tag, s in (("A", 1), ("B", -1)):
            conds[tag] = Condition(
                f"Put the {NAME[obj]} {_say(obj, dest)}, carrying it past the {words[s * sgn]} "
                f"side of the straight path.",
                (Step("via", obj, region=boxes[tag], final=False), _put(obj, dest)),
                ordered=True,
            )
        _add(
            Scene(
                _counter("MO", mother),
                mother,
                "motion",
                "carry_path_side",
                conds,
                prior="demos carry the object along their own habitual path",
                objects=(obj,),
                notes="via boxes: 0.5x0.5 m, 0.30-1.80 m high, 0.45 m off "
                "the straight start-to-receptacle line at its midpoint",
            )
        )


_motion_scenes()


# ---------------------------------------------------------------------- five-finger (Wuji)
# HumanoidDojo Tac S01-S04: G1 + Wuji five-finger hands in one convenience-store counter
# scene (fivefinger-cpu bundle). Upstream ships demos and a control interface but no scorer,
# so the Standard entries are scored by tasks/monitor.py with the predicates noted below.
# "Rightmost/leftmost" follow the S02 prompt: as seen when facing the grill.
NAME.update(
    {
        "sausage_skewer_0": "rightmost sausage skewer",
        "sausage_skewer_1": "middle sausage skewer",
        "sausage_skewer_2": "leftmost sausage skewer",
        "sugar_cube_01": "sugar cube",
        "sweep_ball": "white paper ball",
        "oden_meat_balls_*": "beef meatball skewer",
        "oden_fish_cake_*": "fish cake skewer",
        "oden_surimi_balls_*": "surimi ball skewer",
        "oden_fish_balls_*": "fish ball skewer",
    }
)
PLACE.update(
    {
        "foil_tray": ("in", "the foil tray"),
        "white_mug": ("in", "the coffee cup"),
        "oden_paper_cup": ("in", "the red paper tube"),
        "cleaning_dustpan": ("in", "the dustpan"),
        "sugar_bowl": ("in", "the sugar bowl"),
        "counter": ("on", "the counter"),
        "grill": ("in", "the sausage grill"),
    }
)
WUJI_PROMPTS = {
    "S01": "Walk forward to the oden cooker and turn left. Pinch the bamboo stick of the beef meatball skewer in the lower-right corner of the target compartment and lift it. Place it into the red paper tube on the right-hand side",
    "S02": "Walk forward to the grill and turn left. Grasp the bamboo stick of the rightmost sausage skewer. Lift the skewer off the sausage grill and place it in the tray on the right.",
    "S03": "Start in front of the short side of the counter. Pick up the dustpan with your left hand and the broom with your right hand. Turn around to your right and walk to the white table to the right of your initial facing direction. Sweep the white paper ball into the dustpan.",
    "S04": "Walk forward to the coffee machine and turn left. Pinch a sugar cube from the bowl with your thumb and index finger, place it into the cup containing coffee, and release it.",
}
WUJI_STANDARD = {
    # task: (step, note)
    "S01": (
        Step("in", "oden_meat_balls_*", "oden_paper_cup"),
        "scored as any beef meatball skewer resting in the paper tube (the prompt's "
        "compartment corner is not encoded in the released assets)",
    ),
    "S02": (Step("in", "sausage_skewer_0", "foil_tray"), "rightmost skewer in the foil tray"),
    "S03": (Step("in", "sweep_ball", "cleaning_dustpan"), "paper ball inside the dustpan"),
    "S04": (Step("in", "sugar_cube_01", "white_mug"), "sugar cube inside the coffee cup"),
}
for _t, (_step, _note) in WUJI_STANDARD.items():
    _add(
        Scene(
            f"HD-{_t}",
            _t,
            "standard",
            "",
            {"A": Condition(WUJI_PROMPTS[_t], (_step,))},
            prior="official five-finger task",
            notes=_note,
            embodiment="g1_wuji",
        )
    )

_WUJI_VARIANTS = [
    # split, mother, factor, prior, {tag: (instruction, steps, keep)}
    (
        "spatial",
        "S02",
        "which_identical_object",
        "all S02 demos take the rightmost skewer",
        {
            "A": (
                "Lift the middle sausage skewer off the grill and place it in the foil tray.",
                (_put("sausage_skewer_1", "foil_tray"),),
                ("sausage_skewer_0", "sausage_skewer_2"),
            ),
            "B": (
                "Lift the leftmost sausage skewer off the grill and place it in the foil tray.",
                (_put("sausage_skewer_2", "foil_tray"),),
                ("sausage_skewer_0", "sausage_skewer_1"),
            ),
        },
    ),
    (
        "spatial",
        "S02",
        "placement_left_right",
        "all S02 demos put the skewer in the foil tray",
        {
            "A": (
                "Take the rightmost sausage skewer off the grill and lay it on the left part of the counter.",
                (_put("sausage_skewer_0", "counter", "left"),),
                (),
            ),
            "B": (
                "Take the rightmost sausage skewer off the grill and lay it on the right part of the counter.",
                (_put("sausage_skewer_0", "counter", "right"),),
                (),
            ),
        },
    ),
    (
        "composition",
        "S02",
        "subtask_chain_order",
        "each S02 demo moves one skewer",
        {
            "A": (
                "First put the rightmost sausage skewer in the foil tray, then the middle one.",
                (_put("sausage_skewer_0", "foil_tray"), _put("sausage_skewer_1", "foil_tray")),
                (),
            ),
            "B": (
                "First put the middle sausage skewer in the foil tray, then the rightmost one.",
                (_put("sausage_skewer_1", "foil_tray"), _put("sausage_skewer_0", "foil_tray")),
                (),
            ),
        },
    ),
    # S04 left/right on the counter was dropped: in the upstream initial state the sugar cube
    # keeps jittering in its bowl (~1.5 rad/s), so a variant fails the reset-validity check.
    (
        "semantic",
        "S01",
        "object_category",
        "all S01 demos take a beef meatball skewer",
        {
            "A": (
                "Pinch the bamboo stick of a fish cake skewer and place it into the red paper tube.",
                (_put("oden_fish_cake_*", "oden_paper_cup"),),
                (),
            ),
            "B": (
                "Pinch the bamboo stick of a surimi ball skewer and place it into the red paper tube.",
                (_put("oden_surimi_balls_*", "oden_paper_cup"),),
                (),
            ),
            "C": (
                "Pinch the bamboo stick of a fish ball skewer and place it into the red paper tube.",
                (_put("oden_fish_balls_*", "oden_paper_cup"),),
                (),
            ),
        },
    ),
    (
        "rebind",
        "S01",
        "target_receptacle",
        "all S01 demos use the red paper tube",
        {
            "A": (
                "Pinch the bamboo stick of a beef meatball skewer and lay it on the counter.",
                (_put("oden_meat_balls_*", "counter"),),
                (),
            ),
            "B": (
                "Pinch the bamboo stick of a beef meatball skewer and lay it on the sausage grill.",
                (_put("oden_meat_balls_*", "grill"),),
                (),
            ),
        },
    ),
]
_SPLIT_CODE = {"spatial": "SP", "rebind": "RB", "composition": "CO", "semantic": "SE"}
for _split, _m, _factor, _prior, _conds in _WUJI_VARIANTS:
    _add(
        Scene(
            _counter(_SPLIT_CODE[_split], _m),
            _m,
            _split,
            _factor,
            {
                k: Condition(text, steps, ordered=_split == "composition", keep=keep)
                for k, (text, steps, keep) in _conds.items()
            },
            prior=_prior,
            embodiment="g1_wuji",
        )
    )
