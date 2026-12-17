"""The ManiSkill3 Instruct scenes: one Scene per counterfactual group.

Training data (the prior every variant is designed against) is the official setting of six
single-arm mother tasks, each with its own fixed objects and goal:

  PickCube-v1      red cube, lifted to the green goal sphere in the air
  StackCube-v1     red cube stacked on the green cube
  PlaceSphere-v1   blue sphere put in the small bin
  PushCube-v1      blue cube pushed away from the robot onto the red and white target
  PullCube-v1      blue cube pulled towards the robot onto the red and white target
  StackPyramid-v1  red and green cubes side by side, blue cube on top of both

In each scene the training object and its training goal stay present where they matter, so the
habit is available and must fail (``Scene.prior`` lists it; tools/audit.py checks it).
"""

from __future__ import annotations

from .spec import (
    BLUE,
    GREEN,
    PURPLE,
    RED,
    YELLOW,
    Catalog,
    Condition,
    Marker,
    Obj,
    Region,
    Scene,
    Step,
    Wall,
)

CAT = Catalog()


# ---------------------------------------------------------------- object helpers
def cube(name, xy, color=RED, label="", half=0.02):
    return Obj(name, "cube", xy, color=color, half=half, label=label)


def sphere(name, xy, color=BLUE, label="blue ball"):
    return Obj(name, "sphere", xy, color=color, label=label)


def ycb(name, model, xy, label, yaw=0.0):
    return Obj(name, "ycb", xy, model=model, label=label, yaw=yaw)


def bin_(name="bin", xy=(0.10, 0.0), half=0.04, label="bin"):
    """A shallow square bin; the PlaceSphere bin has inner half width 0.02, ours fit a cube."""
    return Obj(name, "bin", xy, color=(0.6, 0.6, 0.6), half=half, label=label)


def goal(name="goal", xyz=(0.05, 0.0, 0.18)):
    """The PickCube green goal sphere."""
    return Marker(name, xyz, radius=0.025, style="goal", color=GREEN)


def target(name="target", xy=(0.12, 0.0), radius=0.05):
    """The PushCube / PullCube red and white target disk."""
    return Marker(name, (xy[0], xy[1], 0.0), radius=radius, style="target")


def spot(name, xy, color=YELLOW, radius=0.03):
    return Marker(name, (xy[0], xy[1], 0.0), radius=radius, style="spot", color=color)


def hidden(name, xy, radius=0.03):
    return Marker(name, (xy[0], xy[1], 0.0), radius=radius, style="hidden")


def lift(obj, marker="goal", final=False):
    return Step("lift", obj, marker, tol=0.025, final=final)


def place(obj, marker, tol=0.03):
    return Step("place", obj, marker, tol=tol)


def push(obj, marker="target", tol=0.05, final=True):
    return Step("push", obj, marker, tol=tol, final=final)


def stack(obj, below, final=True):
    return Step("stack", obj, below, tol=0.01, final=final)


def into(obj, bin_name="bin", final=True):
    return Step("in", obj, bin_name, final=final)


def via(obj, region):
    return Step("via", obj, region, final=False)


# Training objects (colours and roles as in the mother tasks).
TRAIN_RED = cube("cube", (-0.08, 0.0), RED, "red cube")
TRAIN_GREEN = cube("green", (0.02, 0.10), GREEN, "green cube")
TRAIN_BLUE = cube("blue", (-0.08, 0.0), BLUE, "blue cube")
TRAIN_SPHERE = sphere("ball", (-0.08, 0.0))

# Habits.
PICK_HABIT = (lift("cube"),)
STACK_HABIT = (stack("cube", "green"),)
SPHERE_HABIT = (into("ball"),)
PUSH_HABIT = (push("blue"),)

NEW = {  # YCB objects the Panda can grasp from above; none appears in training
    "rubiks": ("077_rubiks_cube", "Rubik's cube"),
    "brick": ("061_foam_brick", "foam brick"),
    "duplo": ("073-a_lego_duplo", "Lego brick"),
    "sponge": ("026_sponge", "sponge"),
    "lemon": ("014_lemon", "lemon"),
    "plum": ("018_plum", "plum"),
    "strawberry": ("012_strawberry", "strawberry"),
    "dice": ("062_dice", "die"),
    "meat_can": ("010_potted_meat_can", "can of potted meat"),
}


def new(key, xy, name=None):
    model, label = NEW[key]
    return ycb(name or key, model, xy, label)


def add(scene: Scene) -> Scene:
    return CAT.add(scene)


# ================================================================ Semantic
# A new object category that never appears in training, next to the training object, under the
# training action. Grounding the new word is the only way to succeed; the habit (act on the
# training object) fails.


def _semantic(group, base, a, b, action, goal_markers, extra=(), habit=(), note=""):
    """``action(name)`` returns the steps for moving the named new object."""
    (ka, kb) = a, b
    objs = (new(ka, (-0.10, -0.12)), new(kb, (-0.10, 0.12)), *extra)
    label_a, label_b = NEW[ka][1], NEW[kb][1]
    verb, tail = action["verb"], action["tail"]
    conds = {
        "A": Condition(f"{verb} the {label_a} {tail}.", action["steps"](ka), keep=(kb,)),
        "B": Condition(f"{verb} the {label_b} {tail}.", action["steps"](kb), keep=(ka,)),
    }
    return add(
        Scene(
            group,
            "semantic",
            base,
            objs,
            conds,
            markers=goal_markers,
            factor="new_object_category",
            prior=habit,
            design_note=note,
        )
    )


LIFT = {"verb": "Lift", "tail": "to the green sphere", "steps": lambda o: (lift(o),)}
PUSH = {"verb": "Push", "tail": "onto the red and white target", "steps": lambda o: (push(o),)}
PULL = {"verb": "Pull", "tail": "onto the red and white target", "steps": lambda o: (push(o),)}
BIN = {"verb": "Put", "tail": "in the bin", "steps": lambda o: (into(o),)}
ONTO_GREEN = {"verb": "Stack", "tail": "on the green cube", "steps": lambda o: (stack(o, "green"),)}

_semantic(
    "MS-SE-01",
    "PickCube-v1",
    "rubiks",
    "brick",
    LIFT,
    (goal(),),
    extra=(cube("cube", (0.0, 0.0), RED, "red cube"),),
    habit=PICK_HABIT,
)
_semantic(
    "MS-SE-02",
    "PickCube-v1",
    "lemon",
    "plum",
    LIFT,
    (goal(),),
    extra=(cube("cube", (0.0, 0.0), RED, "red cube"),),
    habit=PICK_HABIT,
)
_semantic(
    "MS-SE-03",
    "PickCube-v1",
    "duplo",
    "sponge",
    LIFT,
    (goal(),),
    extra=(cube("cube", (0.0, 0.0), RED, "red cube"),),
    habit=PICK_HABIT,
)
_semantic(
    "MS-SE-04",
    "PushCube-v1",
    "brick",
    "duplo",
    PUSH,
    (target(xy=(0.12, 0.0)),),
    extra=(cube("blue", (-0.02, 0.0), BLUE, "blue cube"),),
    habit=PUSH_HABIT,
)
_semantic(
    "MS-SE-05",
    "PushCube-v1",
    "rubiks",
    "meat_can",
    PUSH,
    (target(xy=(0.12, 0.0)),),
    extra=(cube("blue", (-0.02, 0.0), BLUE, "blue cube"),),
    habit=PUSH_HABIT,
)
_semantic(
    "MS-SE-06",
    "PullCube-v1",
    "rubiks",
    "brick",
    PULL,
    (target(xy=(-0.16, 0.0)),),
    extra=(cube("blue", (-0.02, 0.0), BLUE, "blue cube"),),
    habit=(push("blue"),),
    note="Objects start farther from the robot than the target.",
)
_semantic(
    "MS-SE-07",
    "PlaceSphere-v1",
    "lemon",
    "strawberry",
    BIN,
    (),
    extra=(bin_(xy=(0.10, 0.0), half=0.045), sphere("ball", (0.0, 0.0))),
    habit=SPHERE_HABIT,
)
_semantic(
    "MS-SE-08",
    "PlaceSphere-v1",
    "plum",
    "dice",
    BIN,
    (),
    extra=(bin_(xy=(0.10, 0.0), half=0.045), sphere("ball", (0.0, 0.0))),
    habit=SPHERE_HABIT,
)
_semantic(
    "MS-SE-09",
    "StackCube-v1",
    "duplo",
    "dice",
    ONTO_GREEN,
    (),
    extra=(
        cube("cube", (0.0, -0.02), RED, "red cube"),
        cube("green", (0.08, 0.0), GREEN, "green cube"),
    ),
    habit=STACK_HABIT,
)


# ================================================================ Spatial
# Training never names a position; here only a spatial word (left/right, near/far, ordinal,
# a side of a landmark) tells which object or which spot.

L, R = -0.12, 0.12  # y of "left" and "right" (image left is -y)

add(
    Scene(
        "MS-SP-01",
        "spatial",
        "PickCube-v1",
        (cube("cube_left", (-0.05, L)), cube("cube_right", (-0.05, R))),
        {
            "A": Condition(
                "Lift the red cube on the left to the green sphere.",
                (lift("cube_left"),),
                keep=("cube_right",),
            ),
            "B": Condition(
                "Lift the red cube on the right to the green sphere.",
                (lift("cube_right"),),
                keep=("cube_left",),
            ),
        },
        markers=(goal(xyz=(0.05, 0.0, 0.18)),),
        factor="multi_instance_left_right",
    )
)
add(
    Scene(
        "MS-SP-02",
        "spatial",
        "PickCube-v1",
        (cube("cube_near", (-0.14, 0.0)), cube("cube_far", (0.06, 0.0))),
        {
            "A": Condition(
                "Lift the red cube closer to the robot to the green sphere.",
                (lift("cube_near"),),
                keep=("cube_far",),
            ),
            "B": Condition(
                "Lift the red cube farther from the robot to the green sphere.",
                (lift("cube_far"),),
                keep=("cube_near",),
            ),
        },
        markers=(goal(xyz=(-0.04, 0.16, 0.18)),),
        factor="multi_instance_near_far",
    )
)
add(
    Scene(
        "MS-SP-03",
        "spatial",
        "PickCube-v1",
        (cube("cube", (-0.08, 0.0)),),
        {
            "A": Condition(
                "Lift the red cube to the green sphere on the left.", (lift("cube", "goal_left"),)
            ),
            "B": Condition(
                "Lift the red cube to the green sphere on the right.", (lift("cube", "goal_right"),)
            ),
        },
        markers=(goal("goal_left", (0.04, L, 0.16)), goal("goal_right", (0.04, R, 0.16))),
        factor="multi_target_left_right",
    )
)
add(
    Scene(
        "MS-SP-04",
        "spatial",
        "PushCube-v1",
        (cube("blue_left", (-0.06, -0.10), BLUE), cube("blue_right", (-0.06, 0.10), BLUE)),
        {
            "A": Condition(
                "Push the blue cube on the left onto the red and white target.",
                (push("blue_left"),),
                keep=("blue_right",),
            ),
            "B": Condition(
                "Push the blue cube on the right onto the red and white target.",
                (push("blue_right"),),
                keep=("blue_left",),
            ),
        },
        markers=(target(xy=(0.12, 0.0)),),
        factor="multi_instance_left_right",
    )
)
add(
    Scene(
        "MS-SP-05",
        "spatial",
        "PushCube-v1",
        (cube("blue", (-0.08, 0.0), BLUE),),
        {
            "A": Condition(
                "Push the blue cube onto the target on the left.",
                (push("blue", "target_left", tol=0.04),),
            ),
            "B": Condition(
                "Push the blue cube onto the target on the right.",
                (push("blue", "target_right", tol=0.04),),
            ),
        },
        markers=(target("target_left", (0.10, L), 0.04), target("target_right", (0.10, R), 0.04)),
        factor="multi_target_left_right",
    )
)
add(
    Scene(
        "MS-SP-06",
        "spatial",
        "PullCube-v1",
        (cube("blue_left", (0.06, -0.10), BLUE), cube("blue_right", (0.06, 0.10), BLUE)),
        {
            "A": Condition(
                "Pull the blue cube on the left onto the red and white target.",
                (push("blue_left"),),
                keep=("blue_right",),
            ),
            "B": Condition(
                "Pull the blue cube on the right onto the red and white target.",
                (push("blue_right"),),
                keep=("blue_left",),
            ),
        },
        markers=(target(xy=(-0.16, 0.0)),),
        factor="multi_instance_left_right",
    )
)
add(
    Scene(
        "MS-SP-07",
        "spatial",
        "PullCube-v1",
        (cube("blue", (0.08, 0.0), BLUE),),
        {
            "A": Condition(
                "Pull the blue cube onto the target on the left.",
                (push("blue", "target_left", tol=0.04),),
            ),
            "B": Condition(
                "Pull the blue cube onto the target on the right.",
                (push("blue", "target_right", tol=0.04),),
            ),
        },
        markers=(target("target_left", (-0.14, L), 0.04), target("target_right", (-0.14, R), 0.04)),
        factor="multi_target_left_right",
    )
)
add(
    Scene(
        "MS-SP-08",
        "spatial",
        "PlaceSphere-v1",
        (sphere("ball", (-0.08, 0.0)), bin_("bin_left", (0.08, L)), bin_("bin_right", (0.08, R))),
        {
            "A": Condition(
                "Put the blue ball in the bin on the left.", (into("ball", "bin_left"),)
            ),
            "B": Condition(
                "Put the blue ball in the bin on the right.", (into("ball", "bin_right"),)
            ),
        },
        factor="multi_target_left_right",
    )
)
add(
    Scene(
        "MS-SP-09",
        "spatial",
        "PlaceSphere-v1",
        (
            sphere("ball_near", (-0.14, 0.06)),
            sphere("ball_far", (0.02, 0.06)),
            bin_(xy=(0.0, -0.14)),
        ),
        {
            "A": Condition(
                "Put the blue ball closer to the robot in the bin.",
                (into("ball_near"),),
                keep=("ball_far",),
            ),
            "B": Condition(
                "Put the blue ball farther from the robot in the bin.",
                (into("ball_far"),),
                keep=("ball_near",),
            ),
        },
        factor="multi_instance_near_far",
    )
)
add(
    Scene(
        "MS-SP-10",
        "spatial",
        "StackCube-v1",
        (
            cube("cube", (-0.10, 0.0), RED),
            cube("green_left", (0.06, L), GREEN),
            cube("green_right", (0.06, R), GREEN),
        ),
        {
            "A": Condition(
                "Stack the red cube on the green cube on the left.",
                (stack("cube", "green_left"),),
                keep=("green_right",),
            ),
            "B": Condition(
                "Stack the red cube on the green cube on the right.",
                (stack("cube", "green_right"),),
                keep=("green_left",),
            ),
        },
        factor="multi_target_left_right",
    )
)
add(
    Scene(
        "MS-SP-11",
        "spatial",
        "StackCube-v1",
        (
            cube("cube_near", (-0.14, -0.06), RED),
            cube("cube_far", (0.06, -0.06), RED),
            cube("green", (-0.04, 0.12), GREEN),
        ),
        {
            "A": Condition(
                "Stack the red cube closer to the robot on the green cube.",
                (stack("cube_near", "green"),),
                keep=("cube_far",),
            ),
            "B": Condition(
                "Stack the red cube farther from the robot on the green cube.",
                (stack("cube_far", "green"),),
                keep=("cube_near",),
            ),
        },
        factor="multi_instance_near_far",
    )
)
add(
    Scene(
        "MS-SP-12",
        "spatial",
        "StackCube-v1",
        (
            cube("cube_1", (-0.02, -0.12), RED),
            cube("cube_2", (-0.02, 0.0), RED),
            cube("cube_3", (-0.02, 0.12), RED),
        ),
        {
            "A": Condition(
                "Stack the leftmost red cube on the middle red cube.",
                (stack("cube_1", "cube_2"),),
                keep=("cube_3",),
            ),
            "B": Condition(
                "Stack the rightmost red cube on the middle red cube.",
                (stack("cube_3", "cube_2"),),
                keep=("cube_1",),
            ),
        },
        factor="ordinal_in_row",
    )
)
add(
    Scene(
        "MS-SP-13",
        "spatial",
        "StackCube-v1",
        (cube("cube", (-0.12, -0.10), RED), cube("green", (0.04, 0.06), GREEN)),
        {
            "A": Condition(
                "Put the red cube on the table just to the left of the green cube.",
                (place("cube", "left_of_green"),),
            ),
            "B": Condition(
                "Put the red cube on the table just to the right of the green cube.",
                (place("cube", "right_of_green"),),
            ),
        },
        markers=(hidden("left_of_green", (0.04, 0.0)), hidden("right_of_green", (0.04, 0.12))),
        factor="relation_to_landmark",
        prior=STACK_HABIT,
        design_note="Unmarked spots 6 cm beside the green cube; the habit stacks on it.",
    )
)
add(
    Scene(
        "MS-SP-14",
        "spatial",
        "StackCube-v1",
        (cube("cube", (-0.12, -0.12), RED), cube("green", (0.0, 0.08), GREEN)),
        {
            "A": Condition(
                "Put the red cube on the table just in front of the green cube, on the side "
                "closer to the robot.",
                (place("cube", "front_of_green"),),
            ),
            "B": Condition(
                "Put the red cube on the table just behind the green cube, on the side "
                "farther from the robot.",
                (place("cube", "behind_green"),),
            ),
        },
        markers=(hidden("front_of_green", (-0.065, 0.08)), hidden("behind_green", (0.065, 0.08))),
        factor="relation_to_landmark",
        prior=STACK_HABIT,
    )
)


# ================================================================ Rebind
# Seen objects, seen goals, seen actions; only the pairing (which object goes where, or the
# order of a tower) differs from training. The training pairing must fail.


def _rebind(group, base, objs, a, b, prior, markers=(), note=""):
    return add(
        Scene(
            group,
            "rebind",
            base,
            tuple(objs),
            {
                "A": Condition(a[0], a[1], keep=a[2] if len(a) > 2 else ()),
                "B": Condition(b[0], b[1], keep=b[2] if len(b) > 2 else ()),
            },
            markers=tuple(markers),
            factor="rebind_pairing",
            prior=prior,
            design_note=note,
        )
    )


_rebind(
    "MS-RB-01",
    "StackCube-v1",
    [
        cube("cube", (-0.08, -0.08), RED, "red cube"),
        cube("green", (0.04, 0.06), GREEN),
        cube("blue", (-0.08, 0.14), BLUE),
    ],
    ("Stack the green cube on the red cube.", (stack("green", "cube"),)),
    ("Stack the red cube on the blue cube.", (stack("cube", "blue"),)),
    STACK_HABIT,
)
_rebind(
    "MS-RB-02",
    "StackCube-v1",
    [
        cube("cube", (-0.10, -0.12), RED),
        cube("green", (0.04, 0.0), GREEN),
        cube("blue", (-0.10, 0.12), BLUE),
    ],
    (
        "Build a tower with the blue cube at the bottom, the green cube in the middle and the "
        "red cube on top.",
        (stack("green", "blue"), stack("cube", "green")),
    ),
    (
        "Build a tower with the green cube at the bottom, the red cube in the middle and the "
        "blue cube on top.",
        (stack("cube", "green"), stack("blue", "cube")),
    ),
    STACK_HABIT,
    note="StackPyramid puts blue on top of red and green; StackCube red on "
    "green. Both towers reorder them.",
)
_rebind(
    "MS-RB-03",
    "PlaceSphere-v1",
    [
        sphere("ball", (-0.10, -0.10)),
        cube("cube", (-0.10, 0.10), RED, "red cube"),
        cube("green", (0.0, 0.14), GREEN),
        bin_(xy=(0.08, -0.04)),
    ],
    ("Put the red cube in the bin.", (into("cube"),), ("ball", "green")),
    ("Put the green cube in the bin.", (into("green"),), ("ball", "cube")),
    SPHERE_HABIT,
)
_rebind(
    "MS-RB-04",
    "PickCube-v1",
    [
        cube("cube", (-0.06, 0.0), RED),
        cube("blue", (-0.06, -0.12), BLUE),
        sphere("ball", (-0.06, 0.12)),
    ],
    ("Lift the blue cube to the green sphere.", (lift("blue"),), ("cube", "ball")),
    ("Lift the blue ball to the green sphere.", (lift("ball"),), ("cube", "blue")),
    PICK_HABIT,
    markers=[goal(xyz=(0.08, 0.0, 0.18))],
)
_rebind(
    "MS-RB-05",
    "PushCube-v1",
    [
        cube("blue", (-0.06, 0.0), BLUE),
        cube("cube", (-0.06, -0.12), RED),
        cube("green", (-0.06, 0.12), GREEN),
    ],
    ("Push the red cube onto the red and white target.", (push("cube"),), ("blue",)),
    ("Push the green cube onto the red and white target.", (push("green"),), ("blue",)),
    PUSH_HABIT,
    markers=[target(xy=(0.12, 0.0))],
)
_rebind(
    "MS-RB-06",
    "PullCube-v1",
    [
        cube("blue", (0.06, 0.0), BLUE),
        cube("cube", (0.06, -0.12), RED),
        cube("green", (0.06, 0.12), GREEN),
    ],
    ("Pull the red cube onto the red and white target.", (push("cube"),), ("blue",)),
    ("Pull the green cube onto the red and white target.", (push("green"),), ("blue",)),
    (push("blue"),),
    markers=[target(xy=(-0.16, 0.0))],
)
_rebind(
    "MS-RB-07",
    "StackCube-v1",
    [cube("cube", (-0.10, -0.08), RED), cube("green", (0.04, 0.10), GREEN), bin_(xy=(0.08, -0.10))],
    ("Put the red cube in the bin.", (into("cube"),), ("green",)),
    ("Put the red cube on the red and white target.", (place("cube", "target", 0.04),), ("green",)),
    STACK_HABIT,
    markers=[target(xy=(-0.12, 0.14), radius=0.04)],
)
_rebind(
    "MS-RB-09",
    "PickCube-v1",
    [cube("cube", (-0.10, 0.0), RED), bin_(xy=(0.08, -0.12))],
    ("Put the red cube in the bin.", (into("cube"),)),
    ("Put the red cube on the red and white target.", (place("cube", "target", 0.04),)),
    PICK_HABIT,
    markers=[goal(xyz=(0.0, 0.0, 0.18)), target(xy=(0.08, 0.12), radius=0.04)],
)


# ================================================================ Motion
# The training way of moving fails: a wall blocks the straight path, or the object must be held
# in a particular place. Each condition names one admissible way; the walls must not be touched.

WALL_H = 0.06


def _detour(
    group,
    base,
    objs,
    goal_step,
    wall,
    sides,
    markers=(),
    prior=(),
    verb="Push",
    obj="blue",
    what="the blue cube",
    where="onto the red and white target",
    primitive="trajectory",
):
    """Two conditions: go around the left or the right end of ``wall``."""
    cx, cy, _ = wall.center
    half_y = wall.size[1] / 2
    regions = (
        Region("left_gap", (cx - 0.03, cy - half_y - 0.14, 0.0), (cx + 0.03, cy - half_y, 0.10)),
        Region("right_gap", (cx - 0.03, cy + half_y, 0.0), (cx + 0.03, cy + half_y + 0.14, 0.10)),
    )
    conds = {
        k: Condition(
            f"{verb} {what} {where}, going around the {side} end of the wooden wall "
            "without touching it.",
            (via(obj, f"{side}_gap"), goal_step),
            ordered=True,
            avoid=(wall.name,),
        )
        for k, side in zip("AB", sides, strict=True)
    }
    return add(
        Scene(
            group,
            "motion",
            base,
            tuple(objs),
            conds,
            markers=tuple(markers),
            walls=(wall,),
            regions=regions,
            factor="obstacle_wall",
            primitive=primitive,
            prior=prior,
        )
    )


_detour(
    "MS-MO-01",
    "PushCube-v1",
    [cube("blue", (-0.12, 0.0), BLUE)],
    push("blue"),
    Wall("wall", (0.0, 0.0, WALL_H / 2), (0.02, 0.10, WALL_H)),
    ("left", "right"),
    markers=[target(xy=(0.13, 0.0))],
    prior=PUSH_HABIT,
)
_detour(
    "MS-MO-02",
    "PullCube-v1",
    [cube("blue", (0.10, 0.0), BLUE)],
    push("blue"),
    Wall("wall", (0.0, 0.0, WALL_H / 2), (0.02, 0.10, WALL_H)),
    ("left", "right"),
    markers=[target(xy=(-0.12, 0.0))],
    prior=(push("blue"),),
    verb="Pull",
)


# Not built: carrying an object around the left or right end of a 14 cm wall (the training
# habit carries it straight over at about 10 cm). The planner's paths for a held object beside
# the wall end touched the wall or missed the gap in about half the seeds.
PENDING = {
    "MS-MO-03": "stack the red cube on the green cube around the left / right end of a wall",
    "MS-MO-04": "put the blue ball in the bin around the left / right end of a wall",
    "MS-MO-05": "move the red cube onto the yellow spot around the left / right end of a wall",
    # A ball set down on a flat target keeps rolling (about 2 cm/s, barely damped) and never rests.
    "MS-RB-08": "put the blue ball on a flat target instead of in the training bin",
}

# Grasp location: a long bar must be held by one named end (training grasps cubes at the centre).
BAR = Obj("bar", "cube", (-0.04, 0.0), color=PURPLE, half=(0.015, 0.08, 0.015), label="purple bar")
for group, base, goal_step, where, markers, prior in (
    (
        "MS-MO-06",
        "PickCube-v1",
        lift("bar", "goal"),
        "and lift it to the green sphere",
        (goal(xyz=(0.04, 0.0, 0.18)),),
        (),
    ),
    (
        "MS-MO-07",
        "PlaceSphere-v1",
        place("bar", "spot", 0.04),
        "and set it down on the yellow spot",
        (spot("spot", (0.08, 0.14), radius=0.04),),
        (),
    ),
):
    add(
        Scene(
            group,
            "motion",
            base,
            (BAR,),
            {
                "A": Condition(
                    f"Pick up the purple bar by its left end {where}.",
                    (Step("grasp", "bar", "left_end", final=False), goal_step),
                    ordered=True,
                ),
                "B": Condition(
                    f"Pick up the purple bar by its right end {where}.",
                    (Step("grasp", "bar", "right_end", final=False), goal_step),
                    ordered=True,
                ),
            },
            markers=markers,
            factor="grasp_location",
            primitive="grasp",
            prior=prior,
            design_note="The bar is 16 cm long along y; an end means the outer quarter. A grasp at "
            "the centre, as training does on cubes, satisfies neither.",
        )
    )


# ================================================================ Composition
# Two trained skills chained into one new task; the two conditions are the two orders, scored
# by the order the steps first hold.


def _chain(group, base, objs, first, second, markers=(), note=""):
    (ia, sa), (ib, sb) = first, second
    conds = {
        "A": Condition(f"First {ia}, then {ib}.", (*sa, *sb), ordered=True),
        "B": Condition(f"First {ib}, then {ia}.", (*sb, *sa), ordered=True),
    }
    return add(
        Scene(
            group,
            "composition",
            base,
            tuple(objs),
            conds,
            markers=tuple(markers),
            factor="skill_chain_order",
            design_note=note,
        )
    )


_chain(
    "MS-CO-01",
    "PickCube-v1",
    [cube("cube", (-0.10, -0.10), RED), cube("blue", (-0.08, 0.10), BLUE)],
    ("lift the red cube to the green sphere and set it back down", (lift("cube"),)),
    ("push the blue cube onto the red and white target", (push("blue"),)),
    markers=[goal(xyz=(-0.04, -0.10, 0.18)), target(xy=(0.08, 0.10))],
)
_chain(
    "MS-CO-02",
    "StackCube-v1",
    [
        cube("cube", (-0.10, -0.12), RED),
        cube("green", (0.04, -0.12), GREEN),
        sphere("ball", (-0.10, 0.10)),
        bin_(xy=(0.06, 0.12), half=0.02),
    ],
    ("stack the red cube on the green cube", (stack("cube", "green"),)),
    ("put the blue ball in the bin", (into("ball"),)),
)
_chain(
    "MS-CO-03",
    "StackCube-v1",
    [
        cube("cube", (-0.10, -0.12), RED),
        cube("green", (0.04, -0.12), GREEN),
        cube("blue", (0.05, 0.10), BLUE),
    ],
    ("stack the red cube on the green cube", (stack("cube", "green"),)),
    ("pull the blue cube onto the red and white target", (push("blue"),)),
    markers=[target(xy=(-0.14, 0.10))],
)
_chain(
    "MS-CO-04",
    "PushCube-v1",
    [
        cube("blue_a", (-0.12, -0.12), BLUE, "blue cube on the left"),
        cube("blue_b", (0.05, 0.10), BLUE, "blue cube on the right"),
    ],
    ("push the blue cube on the left onto the far target", (push("blue_a", "far_target"),)),
    ("pull the blue cube on the right onto the near target", (push("blue_b", "near_target"),)),
    markers=[target("far_target", (0.06, -0.10), 0.05), target("near_target", (-0.14, 0.10), 0.05)],
)
_chain(
    "MS-CO-05",
    "PlaceSphere-v1",
    [
        sphere("ball", (-0.10, -0.12)),
        bin_(xy=(0.06, -0.12), half=0.02),
        cube("blue", (0.05, 0.10), BLUE),
    ],
    ("put the blue ball in the bin", (into("ball"),)),
    ("pull the blue cube onto the red and white target", (push("blue"),)),
    markers=[target(xy=(-0.14, 0.10))],
)
_chain(
    "MS-CO-06",
    "StackCube-v1",
    [
        cube("cube", (-0.10, -0.12), RED),
        cube("green", (0.04, -0.12), GREEN),
        cube("blue", (-0.10, 0.10), BLUE),
    ],
    ("stack the red cube on the green cube", (stack("cube", "green"),)),
    ("push the blue cube onto the red and white target", (push("blue"),)),
    markers=[target(xy=(0.08, 0.10))],
)
_chain(
    "MS-CO-07",
    "PickCube-v1",
    [
        cube("cube", (-0.10, -0.12), RED),
        sphere("ball", (-0.10, 0.10)),
        bin_(xy=(0.06, 0.12), half=0.02),
    ],
    ("lift the red cube to the green sphere and set it back down", (lift("cube"),)),
    ("put the blue ball in the bin", (into("ball"),)),
    markers=[goal(xyz=(-0.04, -0.12, 0.18))],
)
SCENES = {scene.group: scene for scene in CAT.scenes}
