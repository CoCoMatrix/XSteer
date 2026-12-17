"""Scene and success specifications for the ManiSkill3 benchmark tasks.

This module does not import the simulator. A scene lists the objects, markers and fixed walls
that one counterfactual group shares; each condition of the group lists the steps that make it
succeed. tasks/scene_env.py builds a scene in ManiSkill3, tasks/monitor.py scores a condition and
tasks/solvers.py solves it with the ManiSkill motion planner.

World frame (ManiSkill3 table scenes): the table top is z = 0, the Panda base stands at
x = -0.615 m, x points away from the robot and z is up. The front camera looks back at the
robot from +x, so the left of its image is -y. "Left" and "right" in every instruction mean the
left and right of the front camera image; "closer to the robot" means smaller x.
"""

from __future__ import annotations

from dataclasses import dataclass, field

RED = (1.0, 0.0, 0.0)
GREEN = (0.0, 1.0, 0.0)
BLUE = (12 / 255, 42 / 255, 160 / 255)  # the PushCube / PullCube / PlaceSphere blue
YELLOW = (0.95, 0.80, 0.10)
PURPLE = (0.55, 0.20, 0.75)
WOOD = (0.62, 0.45, 0.30)
GREY = (0.55, 0.55, 0.55)

HALF = 0.02  # half edge of every training cube, radius of the training sphere


@dataclass(frozen=True)
class Obj:
    """A movable object, or a fixture (bin) when ``fixed``."""

    name: str
    kind: str  # "cube", "sphere", "ycb" or "bin"
    xy: tuple[float, float]
    color: tuple[float, float, float] = RED
    # cube half edge (or half extents), sphere radius, bin inner half width
    half: float | tuple[float, float, float] = HALF
    model: str = ""  # YCB model id for kind "ycb"
    yaw: float = 0.0  # degrees
    label: str = ""  # words the instructions use for it

    @property
    def fixed(self) -> bool:
        return self.kind == "bin"


@dataclass(frozen=True)
class Marker:
    """A visual target without collision.

    ``style`` "goal" is the PickCube green sphere (any height); "target" is the PushCube red and
    white disk on the table; "spot" is a small flat coloured disk; "hidden" is not rendered.
    """

    name: str
    xyz: tuple[float, float, float]
    radius: float = 0.03
    style: str = "target"
    color: tuple[float, float, float] = GREEN


@dataclass(frozen=True)
class Wall:
    """A fixed box with collision."""

    name: str
    center: tuple[float, float, float]
    size: tuple[float, float, float]
    color: tuple[float, float, float] = WOOD


@dataclass(frozen=True)
class Region:
    """An invisible axis-aligned box used by via checks."""

    name: str
    lo: tuple[float, float, float]
    hi: tuple[float, float, float]


@dataclass(frozen=True)
class Step:
    """One success atom.

    Kinds (``obj`` is an object name, or "tcp" for reach and via):
      lift   obj centre within tol of a marker (3D); logged once
      place  obj rests on the table within tol of a marker (xy); "a|b" accepts either marker
      push   as place, and obj never left the table on the way (it was pushed or pulled)
      stack  obj rests on top of target (an object), centred within tol
      in     obj rests inside the bin named by target
      via    obj (or the tcp) entered the region named by target; logged once
      reach  tcp within tol of a marker
      grasp  the gripper holds obj with the TCP in the named end ("left_end" or "right_end")
             of its long axis; logged once
    ``final`` steps must also hold at the end of the episode.
    """

    kind: str
    obj: str
    target: str
    tol: float = 0.025
    final: bool = True
    text: str = ""

    @property
    def key(self) -> str:
        return f"{self.kind}:{self.obj}:{self.target}:{self.tol:g}"


@dataclass(frozen=True)
class Condition:
    instruction: str
    steps: tuple[Step, ...]
    ordered: bool = False  # steps must first hold in the listed order
    keep: tuple[str, ...] = ()  # objects that must not move (more than 2 cm)
    avoid: tuple[str, ...] = ()  # walls nothing may touch


@dataclass(frozen=True)
class Scene:
    group: str  # design id, e.g. "MS-SP-01"
    split: str
    base_task: str  # the mother task, a ManiSkill3 env id such as "PickCube-v1"
    objects: tuple[Obj, ...]
    conditions: dict[str, Condition]
    markers: tuple[Marker, ...] = ()
    walls: tuple[Wall, ...] = ()
    regions: tuple[Region, ...] = ()
    factor: str = ""
    primitive: str = ""  # motion only: grasp, trajectory or height
    jitter: float = 0.02  # uniform xy shift of the whole layout per seed (m)
    design_note: str = ""
    prior: tuple[Step, ...] = ()  # what the training habit does here; must fail every condition
    hints: dict = field(default_factory=dict)  # solver hints, e.g. {"via:...": "over"}

    @property
    def task(self) -> str:
        return "XSteer-" + self.group.replace("MS-", "") + "-v1"

    def obj(self, name: str) -> Obj:
        return next(o for o in self.objects if o.name == name)

    def marker(self, name: str) -> Marker:
        return next(m for m in self.markers if m.name == name)

    def atoms(self) -> list[Step]:
        """Every step any condition or prior uses, so all conditions share one event log."""
        seen: dict[str, Step] = {}
        for cond in self.conditions.values():
            for step in cond.steps:
                seen.setdefault(step.key, step)
        for step in self.prior:
            seen.setdefault(step.key, step)
        return list(seen.values())

    def pushed_objects(self) -> list[str]:
        steps = [s for c in self.conditions.values() for s in c.steps] + list(self.prior)
        return sorted({s.obj for s in steps if s.kind == "push"})

    def avoid_walls(self) -> list[str]:
        return sorted({w for c in self.conditions.values() for w in c.avoid})


class Catalog:
    def __init__(self) -> None:
        self.scenes: list[Scene] = []

    def add(self, scene: Scene) -> Scene:
        if any(s.group == scene.group for s in self.scenes):
            raise ValueError(f"duplicate scene {scene.group}")
        self.scenes.append(scene)
        return scene
