"""The DexSuite Instruct scenes: one Scene per counterfactual group of the design table.

Group IDs follow the reviewed design (design-v1, 2026-12-08). Every condition changes one factor
against its DexSuite mother task; see spec.py for the frame and the step kinds.
"""

from __future__ import annotations

from dataclasses import replace

from .spec import (
    BLUE,
    CUBE_COLOR,
    GREEN,
    GREY,
    RED,
    Block,
    Catalog,
    Condition,
    Marker,
    Obj,
    Region,
    Scene,
    Step,
)

UMI_ALLEGRO = ("franka_umi_tacticle", "allegro")
ROBOTIQ_ALLEGRO = ("robotiq", "allegro")
ALLEGRO = ("allegro",)

CAT = Catalog()


def cube(name, xy, color=CUBE_COLOR, z=0.0, label="cube"):
    return Obj(name, "cube", xy, color=color, z=z, label=label)


def goal(name="goal", xy=(0.52, 0.22), z=0.01, **kw):
    """The red pick-place / push goal sphere of the mother tasks, on the table."""
    return Marker(name, (xy[0], xy[1], z), **kw)


def place(obj, target, **kw):
    return Step("place", obj, target, **kw)


def keep_others(scene_objs, *targets):
    return tuple(o for o in scene_objs if o not in targets)


# ---------------------------------------------------------------- Semantic: pick_place
# Training language names only "pick_place" and the scene holds one cube; following the habit
# (move the cube to the goal) leaves the named object behind and moves a kept object.


def _semantic_pick_place(group, a, b, note=""):
    (a_name, a_asset, a_word, a_scale), (b_name, b_asset, b_word, b_scale) = a, b
    objs = (
        cube("cube", (0.40, 0.00)),
        Obj(a_name, a_asset, (0.33, -0.17), scale=a_scale, label=a_word),
        Obj(b_name, b_asset, (0.47, -0.14), scale=b_scale, label=b_word),
    )
    names = [o.name for o in objs]
    conds = {}
    for key, (name, word) in {"A": (a_name, a_word), "B": (b_name, b_word)}.items():
        conds[key] = Condition(
            f"Place the {word} on the red marker.",
            (place(name, "goal", text=f"place the {word} on the red marker"),),
            keep=keep_others(names, name),
        )
    CAT.add(
        Scene(
            group,
            "semantic",
            "pick_place",
            objs,
            conds,
            markers=(goal(),),
            factor="new_object_category",
            design_note=note,
            prior=(place("cube", "goal"),),
        )
    )


_semantic_pick_place(
    "DS-SE-01", ("banana", "food/banana", "banana", 0.8), ("pear", "food/pear", "pear", 1.0)
)
_semantic_pick_place(
    "DS-SE-02",
    ("tennis_ball", "shape/tennis_ball", "tennis ball", 1.0),
    ("rubiks_cube", "shape/rubiks_cube", "Rubik's cube", 0.8),
)
_semantic_pick_place(
    "DS-SE-03",
    ("golf_ball", "shape/golf_ball", "golf ball", 1.0),
    ("padlock", "tools/padlock", "padlock", 1.0),
    note="v1 listed a die; the die asset has no MJCF file. A padlock replaces it (a racquetball "
    "was tried and rolls off the marker).",
)
_semantic_pick_place(
    "DS-SE-04",
    ("airplane", "task/a_toy_airplane", "toy airplane", 0.45),
    ("lego", "task/a_lego_duplo", "Lego brick", 1.0),
)
_semantic_pick_place(
    "DS-SE-05",
    ("tuna_can", "food/tuna_fish_can", "tuna can", 1.0),
    ("pudding_box", "food/pudding_box", "pudding box", 0.8),
)

# ---------------------------------------------------------------- Semantic: lift
LIFT_Z = 0.25  # the mother task puts the goal 0.225 m above the cube centre


def _semantic_lift(group, a, b):
    (a_name, a_asset, a_word), (b_name, b_asset, b_word) = a, b
    objs = (
        cube("cube", (0.40, 0.00)),
        Obj(a_name, a_asset, (0.40, -0.16), label=a_word),
        Obj(b_name, b_asset, (0.40, 0.16), label=b_word),
    )
    names = [o.name for o in objs]
    marker = Marker("lift_goal", (0.42, 0.0, LIFT_Z))
    conds = {
        key: Condition(
            f"Lift the {word} up to the red marker.",
            (Step("lift", name, "lift_goal", tol=0.04, final=False, text=f"lift the {word}"),),
            keep=keep_others(names, name),
        )
        for key, (name, word) in {"A": (a_name, a_word), "B": (b_name, b_word)}.items()
    }
    CAT.add(
        Scene(
            group,
            "semantic",
            "lift",
            objs,
            conds,
            markers=(marker,),
            factor="new_object_category",
            prior=(Step("lift", "cube", "lift_goal", tol=0.04, final=False),),
        )
    )


_semantic_lift("DS-SE-06", ("orange", "food/orange", "orange"), ("peach", "food/peach", "peach"))
_semantic_lift(
    "DS-SE-07",
    ("baseball", "shape/baseball", "baseball"),
    ("foam_brick", "shape/foam_brick", "foam brick"),
)
_semantic_lift(
    "DS-SE-08",
    ("soup_can", "food/tomato_soup_can", "tomato soup can"),
    ("soccer_ball", "shape/mini_soccer_ball", "mini soccer ball"),
)

# ---------------------------------------------------------------- Semantic: push


def _semantic_push(group, a, b):
    (a_name, a_asset, a_word, a_scale), (b_name, b_asset, b_word, b_scale) = a, b
    objs = (
        cube("cube", (0.40, 0.04)),
        Obj(a_name, a_asset, (0.29, 0.04), scale=a_scale, label=a_word),
        Obj(b_name, b_asset, (0.52, 0.04), scale=b_scale, label=b_word),
    )
    names = [o.name for o in objs]
    conds = {
        key: Condition(
            f"Push the {word} along the table to the red marker without lifting it.",
            (Step("push", name, "goal", text=f"push the {word} to the red marker"),),
            keep=keep_others(names, name),
        )
        for key, (name, word) in {"A": (a_name, a_word), "B": (b_name, b_word)}.items()
    }
    CAT.add(
        Scene(
            group,
            "semantic",
            "push",
            objs,
            conds,
            markers=(goal(xy=(0.40, -0.18)),),
            factor="new_object_category",
            prior=(Step("push", "cube", "goal"),),
        )
    )


_semantic_push(
    "DS-SE-09",
    ("tuna_can", "food/tuna_fish_can", "tuna can", 1.0),
    ("pudding_box", "food/pudding_box", "pudding box", 0.7),
)
_semantic_push(
    "DS-SE-10",
    ("wood_block", "tools/wood_block", "wooden block", 0.5),
    ("gelatin_box", "food/gelatin_box", "gelatin box", 1.0),
)
_semantic_push(
    "DS-SE-11",
    ("foam_brick", "shape/foam_brick", "foam brick", 1.0),
    ("meat_can", "food/potted_meat_can", "potted meat can", 1.0),
)

# ---------------------------------------------------------------- Semantic: reach
# The training reach target (red sphere) stays in the scene; touching it is the habit.


def _semantic_reach(group, a, b):
    (a_name, a_asset, a_word), (b_name, b_asset, b_word) = a, b
    objs = (
        Obj(a_name, a_asset, (0.42, -0.14), label=a_word),
        Obj(b_name, b_asset, (0.46, 0.14), label=b_word),
    )
    marker = Marker("reach_goal", (0.50, 0.0, 0.30), radius=0.03)
    conds = {
        key: Condition(
            f"Touch the top of the {word} with the hand.",
            (Step("reach", "tcp", name, tol=0.05, final=False, text=f"touch the {word}"),),
            keep=tuple(o.name for o in objs),
            never_reach=("reach_goal",),
        )
        for key, (name, word) in {"A": (a_name, a_word), "B": (b_name, b_word)}.items()
    }
    CAT.add(
        Scene(
            group,
            "semantic",
            "reach",
            objs,
            conds,
            markers=(marker,),
            embodiments=ROBOTIQ_ALLEGRO,
            factor="new_object_category",
            solver="servo",
            prior=(Step("reach", "tcp", "reach_goal", tol=0.05, final=False),),
        )
    )


_semantic_reach(
    "DS-SE-12",
    ("mustard", "food/mustard_bottle", "mustard bottle"),
    ("sugar_box", "food/sugar_box", "sugar box"),
)
_semantic_reach(
    "DS-SE-13", ("coffee_can", "food/master_chef_can", "coffee can"), ("plum", "food/plum", "plum")
)  # v1 listed a strawberry: too low for the Allegro palm to come within 5 cm of its top

# ---------------------------------------------------------------- kitchen helpers
BOWL = dict(asset="kitchen/bowl", scale=1.7, fixed=True, label="bowl")
RACK = dict(
    asset="kitchen/dish_rack", scale=0.8, euler=(90.0, 0.0, 0.0), fixed=True, label="dish rack"
)
MAT = dict(
    asset="kitchen/kitchen_mat", scale=0.8, euler=(90.0, 0.0, 0.0), fixed=True, label="kitchen mat"
)
# As in the mother task, the hot plate is visual only and the pan rests on the table under it.
HOT_PLATE = dict(
    asset="kitchen/hot_plate",
    scale=2.0,
    euler=(0.0, 0.0, -90.0),
    fixed=True,
    collision=False,
    z=-0.009,
    label="hot plate",
)
PAN_FLAT = (0.5, 0.5, -0.5, -0.5)  # the pan asset stands upright; the mother lays it flat


def pan(name, xy, z=0.0):
    return Obj(name, "kitchen/pan", xy, quat=PAN_FLAT, z=z, label="pan")


# The mother task's hot plate and burner offsets; the mat sits 0.55 m to its left.
PLATE_XY = (0.48, -0.20)
BURNER_OFFSETS = ((-0.07, 0.14), (-0.10, -0.17), (0.14, 0.17), (0.12, -0.15))
BURNERS = tuple((PLATE_XY[0] + dx, PLATE_XY[1] + dy) for dx, dy in BURNER_OFFSETS)
MAT_XY = (0.48, 0.34)
FREE_BURNERS = "burner_1|burner_2|burner_3"  # burner 0 holds the pan


def hot_plate():
    """The hot plate and its four burners as hidden markers."""
    plate = Obj("hot_plate", xy=PLATE_XY, **HOT_PLATE)
    burners = tuple(
        Marker(f"burner_{i}", (x, y, 0.01), hidden=True) for i, (x, y) in enumerate(BURNERS)
    )
    return plate, burners


PLATE, BURNER_MARKERS = hot_plate()


def bowl(name="bowl", xy=(0.47, 0.22)):
    return Obj(name, xy=xy, **BOWL)


def fruit(name, xy):
    scale = 1.3 if name == "lemon" else 1.0
    return Obj(name, f"food/{name}", xy, scale=scale, label=name)


# ---------------------------------------------------------------- Semantic: fruit bowl
# Training puts the apple and the lemon in the bowl; both stay out here.


def _semantic_fruit(group, a, b):
    objs = (
        bowl(xy=(0.47, 0.24)),
        fruit("apple", (0.33, -0.18)),
        fruit("lemon", (0.48, -0.20)),
        fruit(a, (0.33, 0.02)),
        fruit(b, (0.47, -0.04)),
    )
    movable = ["apple", "lemon", a, b]
    conds = {
        key: Condition(
            f"Put the {name} in the bowl.",
            (Step("in", name, "bowl", text=f"put the {name} in the bowl"),),
            keep=keep_others(movable, name),
        )
        for key, name in {"A": a, "B": b}.items()
    }
    CAT.add(
        Scene(
            group,
            "semantic",
            "pick_place_fruit",
            objs,
            conds,
            embodiments=ALLEGRO,
            factor="new_object_category",
            prior=(Step("in", "apple", "bowl"), Step("in", "lemon", "bowl")),
        )
    )


_semantic_fruit("DS-SE-14", "plum", "peach")
_semantic_fruit("DS-SE-15", "strawberry", "banana")

# ---------------------------------------------------------------- Semantic: rack and pan
CAT.add(
    Scene(
        "DS-SE-16",
        "semantic",
        "pick_place_mug",
        (
            Obj("rack", xy=(0.50, 0.24), **RACK),
            Obj("mug", "kitchen/mug", (0.34, -0.16), label="mug"),
            Obj("plastic_cup", "shape/a_cups", (0.46, -0.10), label="plastic cup"),
            Obj("tennis_ball", "shape/tennis_ball", (0.34, 0.02), label="tennis ball"),
        ),
        {
            "A": Condition(
                "Put the plastic cup in the dish rack.",
                (Step("in", "plastic_cup", "rack", tol=0.05),),
                keep=("mug", "tennis_ball"),
            ),
            "B": Condition(
                "Put the tennis ball in the dish rack.",
                (Step("in", "tennis_ball", "rack", tol=0.05),),
                keep=("mug", "plastic_cup"),
            ),
        },
        embodiments=ALLEGRO,
        factor="new_object_category",
        design_note="v1 listed a glass cup; its asset is a bare mesh, so a tennis ball replaces "
        "it.",
        prior=(Step("in", "mug", "rack", tol=0.05),),
    )
)
CAT.add(
    Scene(
        "DS-SE-17",
        "semantic",
        "pick_place_pan",
        (
            PLATE,
            Obj("mat", xy=MAT_XY, **MAT),
            pan("pan", BURNERS[0]),
            Obj("lid", "kitchen/skillet_lid", (0.22, 0.14), scale=0.7, label="skillet lid"),
            Obj("sponge", "kitchen/sponge", (0.22, -0.30), label="sponge"),
        ),
        {
            "A": Condition(
                "Move the skillet lid onto the kitchen mat.",
                (Step("on", "lid", "mat", tol=0.04),),
                keep=("pan", "sponge"),
            ),
            "B": Condition(
                "Move the sponge onto the kitchen mat.",
                (Step("on", "sponge", "mat", tol=0.04),),
                keep=("pan", "lid"),
            ),
        },
        markers=BURNER_MARKERS,
        embodiments=ALLEGRO,
        factor="new_object_category",
        prior=(Step("on", "pan", "mat", tol=0.04),),
    )
)

# ---------------------------------------------------------------- Spatial: pick_place


def _spatial_pick(group, cubes, a, b, words, note=""):
    objs = tuple(cube(n, xy) for n, xy in cubes)
    names = [o.name for o in objs]
    conds = {}
    for key, name, word in (("A", a, words[0]), ("B", b, words[1])):
        conds[key] = Condition(
            f"Place the {word} cube on the red marker.",
            (place(name, "goal", text=f"place the {word} cube on the red marker"),),
            keep=keep_others(names, name),
        )
    CAT.add(
        Scene(
            group,
            "spatial",
            "pick_place",
            objs,
            conds,
            markers=(goal(),),
            factor="multi_instance_relation",
            design_note=note,
        )
    )


_spatial_pick(
    "DS-SP-01",
    [("cube_left", (0.40, -0.09)), ("cube_right", (0.40, 0.09))],
    "cube_left",
    "cube_right",
    ("left", "right"),
)
_spatial_pick(
    "DS-SP-02",
    [("cube_left", (0.40, -0.13)), ("cube_middle", (0.40, 0.0)), ("cube_right", (0.40, 0.13))],
    "cube_middle",
    "cube_right",
    ("middle", "rightmost"),
)
_spatial_pick(
    "DS-SP-06",
    [("cube_near", (0.28, -0.06)), ("cube_far", (0.54, -0.06))],
    "cube_near",
    "cube_far",
    ("", ""),
)
# SP-06 words read better spelled out.
CAT.scenes[-1] = replace(
    CAT.scenes[-1],
    conditions={
        "A": Condition(
            "Place the cube closer to the robot on the red marker.",
            (place("cube_near", "goal"),),
            keep=("cube_far",),
        ),
        "B": Condition(
            "Place the cube farther from the robot on the red marker.",
            (place("cube_far", "goal"),),
            keep=("cube_near",),
        ),
    },
)


def _unmarked(group, offsets, words, note=""):
    mx, my = 0.47, 0.14
    hidden = tuple(
        Marker(f"spot_{k}", (mx + dx, my + dy, 0.01), hidden=True)
        for k, (dx, dy) in zip("AB", offsets, strict=True)
    )
    conds = {
        k: Condition(
            f"Place the cube {w} the red marker.",
            (place("cube", f"spot_{k}", text=f"place the cube {w} the red marker"),),
        )
        for k, w in zip("AB", words, strict=True)
    }
    CAT.add(
        Scene(
            group,
            "spatial",
            "pick_place",
            (cube("cube", (0.36, -0.12)),),
            conds,
            markers=(goal(xy=(mx, my)), *hidden),
            factor="unmarked_region",
            design_note=note,
            prior=(place("cube", "goal"),),
        )
    )


_unmarked(
    "DS-SP-04", [(0.0, -0.10), (0.0, 0.10)], ("10 cm to the left of", "10 cm to the right of")
)
_unmarked(
    "DS-SP-05",
    [(-0.10, 0.0), (0.10, 0.0)],
    ("10 cm closer to the robot than", "10 cm farther from the robot than"),
)

# ---------------------------------------------------------------- Spatial: lift
CAT.add(
    Scene(
        "DS-SP-07",
        "spatial",
        "lift",
        (cube("cube_left", (0.40, -0.11)), cube("cube_right", (0.40, 0.11))),
        {
            "A": Condition(
                "Lift the left cube up to the red marker above it.",
                (Step("lift", "cube_left", "goal_left", tol=0.03, final=False),),
                keep=("cube_right",),
            ),
            "B": Condition(
                "Lift the right cube up to the red marker above it.",
                (Step("lift", "cube_right", "goal_right", tol=0.03, final=False),),
                keep=("cube_left",),
            ),
        },
        markers=(
            Marker("goal_left", (0.40, -0.11, LIFT_Z)),
            Marker("goal_right", (0.40, 0.11, LIFT_Z)),
        ),
        factor="multi_instance_relation",
    )
)
CAT.add(
    Scene(
        "DS-SP-09",
        "spatial",
        "lift",
        (cube("cube_a", (0.40, -0.16)), cube("cube_b", (0.40, 0.06))),
        {
            "A": Condition(
                "Lift the cube that is closer to the red marker up to the marker.",
                (Step("lift", "cube_b", "goal", tol=0.03, final=False),),
                keep=("cube_a",),
            ),
            "B": Condition(
                "Lift the cube that is farther from the red marker up to the marker.",
                (Step("lift", "cube_a", "goal", tol=0.03, final=False),),
                keep=("cube_b",),
            ),
        },
        markers=(Marker("goal", (0.40, 0.14, LIFT_Z)),),
        factor="multi_instance_relation",
    )
)

# ---------------------------------------------------------------- Spatial: push
CAT.add(
    Scene(
        "DS-SP-10",
        "spatial",
        "push",
        (cube("cube", (0.40, 0.0)),),
        {
            "A": Condition(
                "Push the cube to the left red marker without lifting it.",
                (Step("push", "cube", "goal_left"),),
            ),
            "B": Condition(
                "Push the cube to the right red marker without lifting it.",
                (Step("push", "cube", "goal_right"),),
            ),
        },
        markers=(goal("goal_left", (0.40, -0.18)), goal("goal_right", (0.40, 0.18))),
        factor="multi_target_relation",
    )
)
CAT.add(
    Scene(
        "DS-SP-11",
        "spatial",
        "push",
        (cube("cube_near", (0.31, 0.08)), cube("cube_far", (0.51, 0.08))),
        {
            "A": Condition(
                "Push the cube closer to the robot to the red marker without lifting it.",
                (Step("push", "cube_near", "goal"),),
                keep=("cube_far",),
            ),
            "B": Condition(
                "Push the cube farther from the robot to the red marker without lifting it.",
                (Step("push", "cube_far", "goal"),),
                keep=("cube_near",),
            ),
        },
        markers=(goal(xy=(0.41, -0.14)),),
        factor="multi_instance_relation",
    )
)

# ---------------------------------------------------------------- Spatial: reach


def _spatial_reach(group, a, b, words):
    conds = {
        k: Condition(
            f"Move the hand to the {w} red marker.",
            (Step("reach", "tcp", f"m_{k}", tol=0.05, final=False),),
            never_reach=(f"m_{'B' if k == 'A' else 'A'}",),
        )
        for k, w in zip("AB", words, strict=True)
    }
    CAT.add(
        Scene(
            group,
            "spatial",
            "reach",
            (),
            conds,
            markers=(Marker("m_A", a, radius=0.03), Marker("m_B", b, radius=0.03)),
            embodiments=ROBOTIQ_ALLEGRO,
            factor="multi_target_relation",
            solver="servo",
        )
    )


_spatial_reach("DS-SP-12", (0.45, 0.10, 0.38), (0.45, -0.10, 0.14), ("higher", "lower"))
_spatial_reach("DS-SP-13", (0.45, -0.16, 0.26), (0.45, 0.16, 0.26), ("left", "right"))
_spatial_reach(
    "DS-SP-14",
    (0.32, 0.04, 0.26),
    (0.56, 0.04, 0.26),
    ("closer to the robot", "farther from the robot"),
)
# SP-13: A must be the left marker (-y), as above.

# ---------------------------------------------------------------- Spatial: kitchen
CAT.add(
    Scene(
        "DS-SP-16",
        "spatial",
        "pick_place_fruit",
        (
            bowl("bowl_left", (0.47, -0.22)),
            bowl("bowl_right", (0.47, 0.22)),
            fruit("apple", (0.32, -0.05)),
            fruit("lemon", (0.32, 0.07)),
        ),
        {
            k: Condition(
                f"Put the apple and the lemon in the {w} bowl.",
                (Step("in", "apple", f"bowl_{w}"), Step("in", "lemon", f"bowl_{w}")),
            )
            for k, w in (("A", "left"), ("B", "right"))
        },
        embodiments=ALLEGRO,
        factor="multi_instance_relation",
    )
)
CAT.add(
    Scene(
        "DS-SP-17",
        "spatial",
        "pick_place_mug",
        (
            Obj("rack", xy=(0.50, 0.25), **RACK),
            Obj("mug_left", "kitchen/mug", (0.36, -0.20), label="mug"),
            Obj("mug_right", "kitchen/mug", (0.36, -0.02), label="mug"),
        ),
        {
            "A": Condition(
                "Put the left mug in the dish rack.",
                (Step("in", "mug_left", "rack", tol=0.05),),
                keep=("mug_right",),
            ),
            "B": Condition(
                "Put the right mug in the dish rack.",
                (Step("in", "mug_right", "rack", tol=0.05),),
                keep=("mug_left",),
            ),
        },
        embodiments=ALLEGRO,
        factor="multi_instance_relation",
    )
)
CAT.add(
    Scene(
        "DS-SP-18",
        "spatial",
        "pick_place_pan",
        (
            PLATE,
            Obj("mat", xy=MAT_XY, **MAT),
            pan("pan_near", BURNERS[1]),
            pan("pan_far", BURNERS[2]),
        ),
        {
            "A": Condition(
                "Move the pan closer to the robot onto the kitchen mat.",
                (Step("on", "pan_near", "mat", tol=0.04),),
                keep=("pan_far",),
            ),
            "B": Condition(
                "Move the pan farther from the robot onto the kitchen mat.",
                (Step("on", "pan_far", "mat", tol=0.04),),
                keep=("pan_near",),
            ),
        },
        embodiments=ALLEGRO,
        factor="multi_instance_relation",
    )
)

# ---------------------------------------------------------------- Rebind
# Objects, targets and actions are all seen in training; only the pairing is new. The training
# target of each object stays in the scene, so the habit is available and must fail.


def _rebind(group, base, objs, a, b, prior, markers=(), note=""):
    movable = [o.name for o in objs if not o.fixed]
    conds = {}
    for k, (text, step) in (("A", a), ("B", b)):
        conds[k] = Condition(text, (step,), keep=keep_others(movable, step.obj))
    CAT.add(
        Scene(
            group,
            "rebind",
            base,
            tuple(objs),
            conds,
            markers=tuple(markers),
            embodiments=ALLEGRO,
            factor="binding_against_training",
            design_note=note,
            prior=prior,
        )
    )


_rebind(
    "DS-RB-01",
    "pick_place_mug",
    [
        Obj("rack", xy=(0.58, 0.30), **RACK),
        bowl(xy=(0.25, 0.25)),
        Obj("mat", xy=(0.42, -0.30), **MAT),
        Obj("mug", "kitchen/mug", (0.38, 0.02), label="mug"),
    ],
    ("Put the mug in the bowl.", Step("in", "mug", "bowl")),
    ("Put the mug on the kitchen mat.", Step("on", "mug", "mat", tol=0.04)),
    prior=(Step("in", "mug", "rack", tol=0.05),),
    note="Adds the dish rack so the training habit (mug into rack) is available.",
)
_rebind(
    "DS-RB-02",
    "pick_place_fruit",
    [
        bowl(xy=(0.25, 0.25)),
        Obj("rack", xy=(0.58, 0.30), **RACK),
        Obj("mat", xy=(0.42, -0.30), **MAT),
        fruit("apple", (0.38, 0.02)),
    ],
    ("Put the apple in the dish rack.", Step("in", "apple", "rack", tol=0.05)),
    ("Put the apple on the kitchen mat.", Step("on", "apple", "mat", tol=0.04)),
    prior=(Step("in", "apple", "bowl"),),
    note="Adds the bowl so the training habit (apple into bowl) is available.",
)
_rebind(
    "DS-RB-03",
    "pick_place_mug",
    [
        PLATE,
        Obj("rack", xy=(0.42, 0.34), **RACK),
        pan("pan", BURNERS[0]),
        Obj("mug", "kitchen/mug", (0.22, 0.10), label="mug"),
    ],
    (
        "Put the mug on one of the empty burners of the hot plate.",
        place("mug", FREE_BURNERS, tol=0.05),
    ),
    ("Put the mug in the pan.", Step("in", "mug", "pan", tol=0.03)),
    prior=(Step("in", "mug", "rack", tol=0.05),),
    markers=BURNER_MARKERS,
)
_rebind(
    "DS-RB-04",
    "pick_place",
    [bowl(xy=(0.45, -0.24)), Obj("rack", xy=(0.55, 0.30), **RACK), cube("cube", (0.36, 0.02))],
    ("Put the cube in the bowl.", Step("in", "cube", "bowl")),
    ("Put the cube in the dish rack.", Step("in", "cube", "rack", tol=0.05)),
    prior=(place("cube", "goal"),),
    markers=(goal(xy=(0.30, 0.20)),),
)
_rebind(
    "DS-RB-05",
    "pick_place_fruit",
    [
        bowl(xy=(0.25, 0.25)),
        Obj("rack", xy=(0.58, 0.30), **RACK),
        Obj("mat", xy=(0.42, -0.30), **MAT),
        fruit("lemon", (0.38, 0.02)),
    ],
    ("Put the lemon in the dish rack.", Step("in", "lemon", "rack", tol=0.05)),
    ("Put the lemon on the kitchen mat.", Step("on", "lemon", "mat", tol=0.04)),
    prior=(Step("in", "lemon", "bowl"),),
)
_rebind(
    "DS-RB-07",
    "pick_place",
    [PLATE, Obj("mat", xy=MAT_XY, **MAT), pan("pan", BURNERS[0]), cube("cube", (0.22, 0.13))],
    ("Put the cube in the pan.", Step("in", "cube", "pan", tol=0.03)),
    ("Put the cube on the kitchen mat.", Step("on", "cube", "mat", tol=0.04)),
    prior=(place("cube", "goal"),),
    markers=(goal(xy=(0.20, -0.32)),),
)
_rebind(
    "DS-RB-10",
    "pick_place",
    [
        cube("cube", (0.40, 0.0)),
        Obj("mug", "kitchen/mug", (0.34, -0.18), label="mug"),
        fruit("apple", (0.48, -0.14)),
    ],
    ("Place the mug on the red marker.", place("mug", "goal", tol=0.04)),
    ("Place the apple on the red marker.", place("apple", "goal", tol=0.04)),
    prior=(place("cube", "goal"),),
    markers=(goal(),),
)
_rebind(
    "DS-RB-11",
    "pick_place_fruit",
    [
        bowl(xy=(0.45, -0.26)),
        pan("pan", (0.47, 0.22)),
        fruit("apple", (0.32, -0.04)),
        fruit("lemon", (0.32, 0.08)),
    ],
    ("Put the apple in the pan.", Step("in", "apple", "pan", tol=0.03)),
    ("Put the lemon in the pan.", Step("in", "lemon", "pan", tol=0.03)),
    prior=(Step("in", "apple", "bowl"), Step("in", "lemon", "bowl")),
)
_rebind(
    "DS-RB-13",
    "pick_place_fruit",
    [PLATE, bowl(xy=(0.30, 0.30)), fruit("apple", (0.22, 0.04)), fruit("lemon", (0.30, 0.13))],
    (
        "Put the apple on one of the burners of the hot plate.",
        place("apple", "burner_0|burner_1|burner_2|burner_3", tol=0.05),
    ),
    (
        "Put the lemon on one of the burners of the hot plate.",
        place("lemon", "burner_0|burner_1|burner_2|burner_3", tol=0.05),
    ),
    prior=(Step("in", "apple", "bowl"), Step("in", "lemon", "bowl")),
    markers=BURNER_MARKERS,
)

# Stack: training always builds a (bottom) - b - c with the same colours.
STACK_CUBES = (
    cube("cube_a", (0.40, -0.16), color=RED, label="red cube"),
    cube("cube_b", (0.40, 0.0), color=GREEN, label="green cube"),
    cube("cube_c", (0.40, 0.16), color=BLUE, label="blue cube"),
)
WORD = {"cube_a": "red", "cube_b": "green", "cube_c": "blue"}


def _stack_pair(group, pairs):
    conds = {}
    for k, (top, bottom) in zip("AB", pairs, strict=True):
        third = ({"cube_a", "cube_b", "cube_c"} - {top, bottom}).pop()
        conds[k] = Condition(
            f"Put the {WORD[top]} cube on top of the {WORD[bottom]} cube.",
            (Step("stack", top, bottom),),
            keep=(third, bottom),
        )
    CAT.add(
        Scene(
            group,
            "rebind",
            "stack",
            STACK_CUBES,
            conds,
            factor="stack_order",
            prior=(Step("stack", "cube_b", "cube_a"), Step("stack", "cube_c", "cube_b")),
        )
    )


_stack_pair("DS-RB-08", [("cube_c", "cube_a"), ("cube_a", "cube_c")])
_stack_pair("DS-RB-09", [("cube_a", "cube_b"), ("cube_b", "cube_c")])


def _tower(group, orders):
    conds = {}
    for k, order in zip("AB", orders, strict=True):
        words = ", then ".join(WORD[c] for c in order)
        conds[k] = Condition(
            f"Build a tower from the bottom up: {words}.",
            (Step("stack", order[1], order[0]), Step("stack", order[2], order[1])),
            ordered=True,
        )
    CAT.add(
        Scene(
            group,
            "rebind",
            "stack",
            STACK_CUBES,
            conds,
            factor="stack_order",
            prior=(Step("stack", "cube_b", "cube_a"), Step("stack", "cube_c", "cube_b")),
        )
    )


_tower("DS-RB-15", [("cube_c", "cube_b", "cube_a"), ("cube_b", "cube_c", "cube_a")])
_tower("DS-RB-16", [("cube_c", "cube_a", "cube_b"), ("cube_a", "cube_c", "cube_b")])

# ---------------------------------------------------------------- Composition
# Chains of seen subtasks that no training task contains, listed step by step.


def _chain(group, base, objs, a, b, markers=(), emb=UMI_ALLEGRO, keep=()):
    conds = {
        k: Condition(text, steps, ordered=True, keep=keep)
        for k, (text, steps) in (("A", a), ("B", b))
    }
    CAT.add(
        Scene(
            group,
            "composition",
            base,
            tuple(objs),
            conds,
            markers=tuple(markers),
            embodiments=emb,
            factor="new_subtask_chain",
        )
    )


_chain(
    "DS-CO-03",
    "lift",
    [cube("cube", (0.40, 0.08))],
    (
        "Lift the cube up to the high red marker, put it back down, then push it to the low red "
        "marker without lifting it.",
        (
            Step("lift", "cube", "lift_goal", tol=0.03, final=False),
            Step("push", "cube", "push_goal"),
        ),
    ),
    (
        "Push the cube to the low red marker without lifting it, then lift it up to the high red "
        "marker.",
        (
            Step("push", "cube", "push_goal", final=False),
            Step("lift", "cube", "lift_goal", tol=0.03, final=False),
        ),
    ),
    markers=(Marker("lift_goal", (0.40, 0.08, LIFT_Z)), goal("push_goal", (0.40, -0.14))),
)
_chain(
    "DS-CO-04",
    "pick_place",
    [cube("cube_left", (0.38, -0.10)), cube("cube_right", (0.38, 0.10))],
    (
        "Place the left cube on the red marker, then push the right cube to the green marker "
        "without lifting it.",
        (place("cube_left", "goal"), Step("push", "cube_right", "push_goal")),
    ),
    (
        "Push the right cube to the green marker without lifting it, then place the left cube on "
        "the red marker.",
        (Step("push", "cube_right", "push_goal"), place("cube_left", "goal")),
    ),
    markers=(goal(xy=(0.54, -0.18)), goal("push_goal", (0.26, 0.10), color=GREEN)),
)
_chain(
    "DS-CO-05",
    "pick_place",
    [
        cube("cube_red", (0.36, -0.08), color=RED, label="red cube"),
        cube("cube_blue", (0.36, 0.08), color=BLUE, label="blue cube"),
    ],
    (
        "Place the red cube on the left marker, then the blue cube on the right marker.",
        (place("cube_red", "goal_left"), place("cube_blue", "goal_right")),
    ),
    (
        "Place the blue cube on the right marker, then the red cube on the left marker.",
        (place("cube_blue", "goal_right"), place("cube_red", "goal_left")),
    ),
    markers=(goal("goal_left", (0.54, -0.16)), goal("goal_right", (0.54, 0.16))),
)
_chain(
    "DS-CO-06",
    "stack",
    STACK_CUBES,
    (
        "Put the green cube on the red cube, then push the blue cube to the marker without "
        "lifting it.",
        (Step("stack", "cube_b", "cube_a"), Step("push", "cube_c", "goal")),
    ),
    (
        "Push the blue cube to the marker without lifting it, then put the green cube on the red "
        "cube.",
        (Step("push", "cube_c", "goal"), Step("stack", "cube_b", "cube_a")),
    ),
    markers=(goal(xy=(0.56, 0.16)),),
)
_chain(
    "DS-CO-07",
    "pick_place",
    [
        cube("cube_red", (0.30, -0.12), color=RED, label="red cube"),
        cube("cube_green", (0.30, 0.0), color=GREEN, label="green cube"),
        cube("cube_blue", (0.30, 0.12), color=BLUE, label="blue cube"),
    ],
    (
        "Place the red cube on the left marker, then the green cube on the middle marker, then "
        "the blue cube on the right marker.",
        (place("cube_red", "m1"), place("cube_green", "m2"), place("cube_blue", "m3")),
    ),
    (
        "Place the blue cube on the right marker, then the green cube on the middle marker, then "
        "the red cube on the left marker.",
        (place("cube_blue", "m3"), place("cube_green", "m2"), place("cube_red", "m1")),
    ),
    markers=(goal("m1", (0.54, -0.14)), goal("m2", (0.54, 0.0)), goal("m3", (0.54, 0.14))),
)
_chain(
    "DS-CO-09",
    "pick_place_mug",
    [
        bowl(xy=(0.48, -0.24)),
        Obj("rack", xy=(0.52, 0.28), **RACK),
        fruit("apple", (0.32, -0.08)),
        Obj("mug", "kitchen/mug", (0.32, 0.10), label="mug"),
    ],
    (
        "Put the apple in the bowl, then put the mug in the dish rack.",
        (Step("in", "apple", "bowl"), Step("in", "mug", "rack", tol=0.05)),
    ),
    (
        "Put the mug in the dish rack, then put the apple in the bowl.",
        (Step("in", "mug", "rack", tol=0.05), Step("in", "apple", "bowl")),
    ),
    emb=ALLEGRO,
)
_chain(
    "DS-CO-10",
    "pick_place_pan",
    [
        PLATE,
        Obj("mat", xy=(0.58, 0.37), **MAT),
        bowl(xy=(0.21, 0.25)),
        pan("pan", BURNERS[0]),
        fruit("apple", (0.36, 0.155)),
    ],
    (
        "Move the pan onto the kitchen mat, then put the apple in the bowl.",
        (Step("on", "pan", "mat", tol=0.04), Step("in", "apple", "bowl")),
    ),
    (
        "Put the apple in the bowl, then move the pan onto the kitchen mat.",
        (Step("in", "apple", "bowl"), Step("on", "pan", "mat", tol=0.04)),
    ),
    emb=ALLEGRO,
)
_chain(
    "DS-CO-11",
    "pick_place_mug",
    [
        bowl(xy=(0.48, -0.24)),
        Obj("rack", xy=(0.52, 0.28), **RACK),
        fruit("apple", (0.30, -0.12)),
        fruit("lemon", (0.30, -0.02)),
        Obj("mug", "kitchen/mug", (0.32, 0.12), label="mug"),
    ],
    (
        "Put the mug in the dish rack, then the apple in the bowl, then the lemon in the bowl.",
        (
            Step("in", "mug", "rack", tol=0.05),
            Step("in", "apple", "bowl"),
            Step("in", "lemon", "bowl"),
        ),
    ),
    (
        "Put the lemon in the bowl, then the apple in the bowl, then the mug in the dish rack.",
        (
            Step("in", "lemon", "bowl"),
            Step("in", "apple", "bowl"),
            Step("in", "mug", "rack", tol=0.05),
        ),
    ),
    emb=ALLEGRO,
)
_chain(
    "DS-CO-14",
    "pick_place",
    [cube("cube", (0.40, -0.04))],
    (
        "Lift the cube up to the high red marker, then place it on the low red marker.",
        (Step("lift", "cube", "lift_goal", tol=0.03, final=False), place("cube", "goal")),
    ),
    (
        "Place the cube on the low red marker, then lift it up to the high red marker.",
        (
            place("cube", "goal", final=False),
            Step("lift", "cube", "lift_goal", tol=0.03, final=False),
        ),
    ),
    markers=(Marker("lift_goal", (0.40, -0.04, LIFT_Z)), goal(xy=(0.52, 0.20))),
)

# ---------------------------------------------------------------- Motion
# The goal is unique and seen; a wall, platform, slot or shelf makes the training motion fail.
# The via regions name the way the instruction asks for.

WALL_X = 0.46
CAT.add(
    Scene(
        "DS-MO-01",
        "motion",
        "pick_place",
        (cube("cube", (0.33, 0.04)),),
        {
            "A": Condition(
                "Carry the cube over the wooden wall to the red marker without touching the wall.",
                (Step("via", "cube", "over_wall", final=False), place("cube", "goal")),
                ordered=True,
                avoid=("wall",),
            ),
            "B": Condition(
                "Carry the cube around the open right end of the wooden wall to the "
                "red marker without touching the wall.",
                (Step("via", "cube", "right_gap", final=False), place("cube", "goal")),
                ordered=True,
                avoid=("wall",),
            ),
        },
        markers=(goal(xy=(0.57, 0.02)),),
        blocks=(Block("wall", (WALL_X, -0.06, 0.10), (0.02, 0.36, 0.20)),),
        regions=(
            Region("over_wall", (WALL_X - 0.06, -0.24, 0.21), (WALL_X + 0.06, 0.12, 0.45)),
            Region("right_gap", (WALL_X - 0.06, 0.14, 0.0), (WALL_X + 0.06, 0.40, 0.20)),
        ),
        factor="obstacle_wall",
        primitive="trajectory",
    )
)
CAT.add(
    Scene(
        "DS-MO-02",
        "motion",
        "push",
        (cube("cube", (0.40, 0.14)),),
        {
            k: Condition(
                f"Push the cube to the red marker, going around the {w} side of the "
                "wooden block, without lifting it and without touching the block.",
                (Step("via", "cube", f"{side}_lane", final=False), Step("push", "cube", "goal")),
                ordered=True,
                avoid=("block",),
            )
            for k, w, side in (("A", "far", "far"), ("B", "near", "near"))
        },
        markers=(goal(xy=(0.40, -0.16)),),
        blocks=(Block("block", (0.40, -0.01, 0.04), (0.08, 0.06, 0.08)),),
        regions=(
            Region("far_lane", (0.46, -0.05, 0.0), (0.58, 0.03, 0.08)),
            Region("near_lane", (0.22, -0.05, 0.0), (0.34, 0.03, 0.08)),
        ),
        factor="obstacle_on_push_line",
        primitive="trajectory",
        design_note="v1 said left/right of the block; along this push line the two ways round "
        "are nearer to and farther from the robot.",
    )
)
CAT.add(
    Scene(
        "DS-MO-04",
        "motion",
        "pick_place_fruit",
        (bowl(xy=(0.50, 0.24)), fruit("apple", (0.34, -0.12)), fruit("lemon", (0.46, -0.14))),
        {
            "A": Condition(
                "Carry the apple and the lemon over the wooden wall into the bowl "
                "without touching the wall.",
                (
                    Step("via", "apple", "over_wall", final=False),
                    Step("via", "lemon", "over_wall", final=False),
                    Step("in", "apple", "bowl"),
                    Step("in", "lemon", "bowl"),
                ),
                avoid=("wall",),
            ),
            "B": Condition(
                "Carry the apple and the lemon around the far end of the wooden wall "
                "into the bowl without touching the wall.",
                (
                    Step("via", "apple", "far_gap", final=False),
                    Step("via", "lemon", "far_gap", final=False),
                    Step("in", "apple", "bowl"),
                    Step("in", "lemon", "bowl"),
                ),
                avoid=("wall",),
            ),
        },
        blocks=(Block("wall", (0.38, 0.06, 0.09), (0.36, 0.02, 0.18)),),
        regions=(
            Region("over_wall", (0.22, 0.0, 0.19), (0.54, 0.12, 0.45)),
            Region("far_gap", (0.57, 0.0, 0.0), (0.70, 0.12, 0.18)),
        ),
        embodiments=ALLEGRO,
        factor="obstacle_wall",
        primitive="trajectory",
    )
)
CAT.add(
    Scene(
        "DS-MO-05",
        "motion",
        "pick_place_mug",
        (
            Obj("rack", xy=(0.50, 0.28), **RACK),
            Obj("mug", "kitchen/mug", (0.34, -0.14), label="mug"),
            Obj("bottle", "food/mustard_bottle", (0.42, 0.06), label="mustard bottle"),
        ),
        {
            k: Condition(
                f"Carry the mug to the dish rack passing {w} the mustard bottle, "
                "without touching the bottle.",
                (Step("via", "mug", lane, final=False), Step("in", "mug", "rack", tol=0.05)),
                ordered=True,
                keep=("bottle",),
            )
            for k, w, lane in (
                ("A", "closer to the robot than", "near_lane"),
                ("B", "farther from the robot than", "far_lane"),
            )
        },
        regions=(
            Region("near_lane", (0.22, 0.02, 0.0), (0.35, 0.10, 0.30)),
            Region("far_lane", (0.49, 0.02, 0.0), (0.62, 0.10, 0.30)),
        ),
        embodiments=ALLEGRO,
        factor="obstacle_bottle",
        primitive="trajectory",
    )
)
CAT.add(
    Scene(
        "DS-MO-06",
        "motion",
        "pick_place_pan",
        (PLATE, Obj("mat", xy=(0.48, 0.36), **MAT), pan("pan", BURNERS[0])),
        {
            "A": Condition(
                "Lift the pan over the wooden block and set it on the kitchen mat, "
                "without touching the block.",
                (Step("via", "pan", "over_block", final=False), Step("on", "pan", "mat", tol=0.04)),
                ordered=True,
                avoid=("block",),
            ),
            "B": Condition(
                "Move the pan around the far end of the wooden block onto the "
                "kitchen mat, without touching the block.",
                (Step("via", "pan", "far_gap", final=False), Step("on", "pan", "mat", tol=0.04)),
                ordered=True,
                avoid=("block",),
            ),
        },
        blocks=(Block("block", (0.40, 0.12, 0.04), (0.36, 0.04, 0.08)),),
        regions=(
            Region("over_block", (0.22, 0.06, 0.10), (0.58, 0.18, 0.45)),
            Region("far_gap", (0.68, 0.06, 0.09), (0.85, 0.18, 0.30)),
        ),
        embodiments=ALLEGRO,
        factor="obstacle_block",
        primitive="trajectory",
    )
)
CAT.add(
    Scene(
        "DS-MO-08",
        "motion",
        "pick_place",
        (cube("cube", (0.32, -0.06)),),
        {
            "A": Condition(
                "Place the cube on the red marker on top of the tall platform, "
                "bringing it in from the side closer to the robot.",
                (Step("via", "cube", "near_side", final=False), place("cube", "goal")),
                ordered=True,
            ),
            "B": Condition(
                "Place the cube on the red marker on top of the tall platform, "
                "bringing it in from the left side.",
                (Step("via", "cube", "left_side", final=False), place("cube", "goal")),
                ordered=True,
            ),
        },
        markers=(Marker("goal", (0.52, 0.12, 0.13), support_z=0.12),),
        blocks=(Block("platform", (0.52, 0.12, 0.06), (0.12, 0.12, 0.12)),),
        regions=(
            Region("near_side", (0.38, 0.06, 0.12), (0.46, 0.18, 0.30)),
            Region("left_side", (0.46, -0.02, 0.12), (0.58, 0.06, 0.30)),
        ),
        factor="raised_goal",
        primitive="height",
    )
)
CAT.add(
    Scene(
        "DS-MO-09",
        "motion",
        "lift",
        (cube("cube", (0.42, 0.0)),),
        {
            "A": Condition(
                "Lift the cube straight up out of the slot to the red marker.",
                (
                    Step("via", "cube", "slot_top", final=False),
                    Step("lift", "cube", "goal", tol=0.03, final=False),
                ),
                ordered=True,
                avoid=("slot_left", "slot_right"),
            ),
            "B": Condition(
                "Slide the cube out of the slot toward the robot, then lift it to the red marker.",
                (
                    Step("via", "cube", "slot_front", final=False),
                    Step("lift", "cube", "goal", tol=0.03, final=False),
                ),
                ordered=True,
                avoid=("slot_left", "slot_right"),
            ),
        },
        markers=(Marker("goal", (0.36, 0.0, LIFT_Z)),),
        blocks=(
            Block("slot_left", (0.42, -0.06, 0.04), (0.14, 0.05, 0.08)),
            Block("slot_right", (0.42, 0.06, 0.04), (0.14, 0.05, 0.08)),
        ),
        regions=(
            Region("slot_top", (0.38, -0.03, 0.10), (0.46, 0.03, 0.20)),
            Region("slot_front", (0.26, -0.04, 0.0), (0.33, 0.04, 0.06)),
        ),
        factor="narrow_slot",
        primitive="trajectory",
        design_note="v1 slid the cube out to the left; the slot walls run along x, so the "
        "open end faces the robot.",
    )
)
CAT.add(
    Scene(
        "DS-MO-10",
        "motion",
        "lift",
        (cube("cube", (0.46, 0.0)),),
        {
            k: Condition(
                f"Slide the cube out from under the board to the {w}, then lift it "
                "to the red marker.",
                (
                    Step("via", "cube", f"{w}_exit", final=False),
                    Step("lift", "cube", "goal", tol=0.03, final=False),
                ),
                ordered=True,
                avoid=("board",),
            )
            for k, w in (("A", "left"), ("B", "right"))
        },
        markers=(Marker("goal", (0.38, 0.0, LIFT_Z)),),
        blocks=(
            Block("board", (0.46, 0.0, 0.10), (0.22, 0.14, 0.02)),
            Block("board_back", (0.58, 0.0, 0.045), (0.02, 0.14, 0.09)),
            Block("board_front", (0.34, 0.0, 0.045), (0.02, 0.14, 0.09)),
        ),
        regions=(
            Region("left_exit", (0.38, -0.22, 0.0), (0.54, -0.09, 0.08)),
            Region("right_exit", (0.38, 0.09, 0.0), (0.54, 0.22, 0.08)),
        ),
        factor="overhang",
        primitive="trajectory",
    )
)
CAT.add(
    Scene(
        "DS-MO-16",
        "motion",
        "push",
        (cube("cube", (0.585, 0.20)),),
        {
            "A": Condition(
                "Pull the cube out of the corner toward the robot first, then push "
                "it to the red marker without lifting it.",
                (Step("via", "cube", "pulled_out", final=False), Step("push", "cube", "goal")),
                ordered=True,
            ),
            "B": Condition(
                "Push the cube along the back wall to the red marker without lifting it.",
                (Step("via", "cube", "along_wall", final=False), Step("push", "cube", "goal")),
                ordered=True,
            ),
        },
        markers=(goal(xy=(0.45, -0.10)),),
        blocks=(
            Block("back_wall", (0.625, 0.0, 0.04), (0.02, 0.60, 0.08), color=GREY),
            Block("side_wall", (0.55, 0.245, 0.04), (0.17, 0.02, 0.08), color=GREY),
        ),
        regions=(
            Region("pulled_out", (0.36, 0.12, 0.0), (0.48, 0.24, 0.08)),
            Region("along_wall", (0.55, -0.02, 0.0), (0.61, 0.10, 0.08)),
        ),
        factor="cornered_object",
        primitive="trajectory",
    )
)

# Motion groups whose success needs a grasp part or approach direction are not built yet:
# they need a robot-driven solver (see README).
PENDING = {
    "DS-MO-03": "reach under a shelf from the left or right: a downward hand and its forearm "
    "cannot fit under the shelf; needs a side approach and a motion planner",
    "DS-MO-07": "drill through a gap: needs a drill-holding solver",
    "DS-MO-11": "handle vs body grasp of a lying mug: contact-part check needs a grasp solver",
    "DS-MO-12": "pan handle vs rim grasp: contact-part check needs a grasp solver",
    "DS-MO-13": "drill handle vs body grasp: contact-part check needs a grasp solver",
    "DS-MO-14": "top vs side grasp: grasp-direction check needs a grasp solver",
    "DS-SP-19": "drill at upper or lower wall target: needs a drill-holding solver",
    "DS-CO-12": "drill then cube: needs a drill-holding solver",
}

SCENES = {scene.group: scene for scene in CAT.scenes}
