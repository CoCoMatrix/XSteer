"""Scene and success specifications for the DexSuite benchmark tasks.

This module does not import the simulator. A scene lists the objects, markers and fixed blocks
that one counterfactual group shares; each condition of the group lists the steps that make it
succeed. tasks/scene_env.py builds a scene in Genesis, and tasks/monitor.py scores a condition.

World frame (DexSuite): the robot base is at the origin, x points away from the robot, z is up,
and the table top is z = 0. The front camera looks back at the robot from +x, so the left of
its image is -y. "Left" and "right" in every instruction mean the left and right of the front
camera image; "closer to the robot" means smaller x.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# Workspace of the Franka in DexSuite: x 0.15-0.65 m, y -0.5-0.5 m.
CENTER = (0.40, 0.0)

RED = (0.85, 0.15, 0.15)
GREEN = (0.20, 0.70, 0.25)
BLUE = (0.20, 0.35, 0.85)
YELLOW = (0.90, 0.80, 0.20)
GREY = (0.55, 0.55, 0.55)
WOOD = (0.62, 0.45, 0.30)
CUBE_COLOR = (0.80, 0.80, 0.80)  # the training cube is untextured

CUBE = 0.05


@dataclass(frozen=True)
class Obj:
    """A movable object, or a fixed fixture when ``fixed``."""

    name: str
    asset: str  # "cube", or a DexSuite asset such as "food/banana"
    xy: tuple[float, float]
    size: float = CUBE  # cube edge
    scale: float = 1.0
    euler: tuple[float, float, float] = (0.0, 0.0, 0.0)
    color: tuple[float, float, float] | None = None
    fixed: bool = False
    z: float = 0.0  # height of the surface the object rests on
    label: str = ""  # words the instructions use for it
    quat: tuple[float, float, float, float] | None = None  # wxyz; overrides euler
    collision: bool = True


@dataclass(frozen=True)
class Marker:
    """A visual target without collision; ``hidden`` markers are not rendered."""

    name: str
    xyz: tuple[float, float, float]
    radius: float = 0.02
    color: tuple[float, float, float] = (1.0, 0.0, 0.0)
    hidden: bool = False
    support_z: float = 0.0  # height an object placed at the marker rests on


@dataclass(frozen=True)
class Block:
    """A fixed box with collision: a wall, platform, shelf or guard."""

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
    """One subgoal.

    kind:
      place    obj rests within tol of marker (xy) on the marker's support; target "a|b"
               accepts any of the markers
      push     as place, and obj is never lifted more than 3 cm above its support
      lift     obj centre comes within tol of marker (event)
      in       obj rests inside container (xy inside its footprint, below its rim)
      on       obj rests on the top surface of support (a fixture, block or object)
      stack    obj rests centred on top of the cube ``target``
      reach    the TCP comes within tol of marker, or of an object's top when target is an obj
      via      obj (or "tcp") passes through region ``target`` (event)
      drill    the drill tip comes within 3 cm of marker with the official pose tolerance
    """

    kind: str
    obj: str
    target: str = ""
    tol: float = 0.03
    final: bool = True  # must still hold at the end; otherwise the first time it held counts
    text: str = ""

    @property
    def key(self) -> str:
        return f"{self.kind}:{self.obj}:{self.target}:{self.tol:g}"


@dataclass(frozen=True)
class Condition:
    instruction: str
    steps: tuple[Step, ...]
    ordered: bool = False
    keep: tuple[str, ...] = ()  # objects that must not move more than 2 cm
    avoid: tuple[str, ...] = ()  # blocks nothing may touch
    never_reach: tuple[str, ...] = ()  # markers the TCP must never come within 5 cm of


@dataclass(frozen=True)
class Scene:
    """One counterfactual group of the design table."""

    group: str  # design ID, e.g. DS-SE-01
    split: str
    base_task: str  # DexSuite mother task
    objects: tuple[Obj, ...]
    conditions: dict[str, Condition]
    markers: tuple[Marker, ...] = ()
    blocks: tuple[Block, ...] = ()
    regions: tuple[Region, ...] = ()
    embodiments: tuple[str, ...] = ("franka_umi_tacticle", "allegro")
    factor: str = ""
    primitive: str | None = None  # Motion: grasp, trajectory or height
    jitter: float = 0.02  # per-seed shift of the whole layout, in metres
    design_note: str = ""
    prior: tuple[Step, ...] = ()  # what the training habit does; it must fail every condition
    solver: str = "teleport"  # teleport or servo
    # condition -> step key -> TCP points the servo passes before that step
    waypoints: dict = field(default_factory=dict)

    @property
    def task(self) -> str:
        return "dexsuite_" + self.group.lower().replace("-", "_")

    def obj(self, name: str) -> Obj:
        for obj in self.objects:
            if obj.name == name:
                return obj
        raise KeyError(name)

    def marker(self, name: str) -> Marker:
        for marker in self.markers:
            if marker.name == name:
                return marker
        raise KeyError(name)

    def atoms(self) -> list[Step]:
        """Every step any condition or prior uses, so all conditions share one event log."""
        seen: dict[str, Step] = {}
        for cond in self.conditions.values():
            for step in cond.steps:
                seen.setdefault(step.key, step)
        for step in self.prior:
            seen.setdefault(step.key, step)
        return list(seen.values())

    def history_objects(self) -> list[str]:
        """Objects whose height history matters (push never lifts)."""
        steps = [s for c in self.conditions.values() for s in c.steps] + list(self.prior)
        names = {s.obj for s in steps if s.kind == "push"}
        return sorted(names)

    def avoid_blocks(self) -> list[str]:
        return sorted({b for c in self.conditions.values() for b in c.avoid})

    def never_reach_markers(self) -> list[str]:
        return sorted({m for c in self.conditions.values() for m in c.never_reach})


EMBODIMENT_NAMES = {"franka_umi_tacticle": "umi", "allegro": "allegro", "robotiq": "robotiq"}


@dataclass
class Catalog:
    scenes: list[Scene] = field(default_factory=list)

    def add(self, scene: Scene) -> None:
        if any(s.group == scene.group for s in self.scenes):
            raise ValueError(f"duplicate group {scene.group}")
        for name, cond in scene.conditions.items():
            if not cond.steps:
                raise ValueError(f"{scene.group}/{name}: no steps")
        self.scenes.append(scene)
