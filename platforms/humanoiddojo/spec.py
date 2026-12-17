"""Scene and success specifications for the HumanoidDojo XSteer tasks (no simulator import).

A ``Scene`` is one counterfactual group built on one official Main task (its mother task):
the mother's compiled MuJoCo scene, seeded spatial reset and SONIC controller are reused
unchanged. ``moves`` relocate free bodies that already exist in that scene (all four
HumanoidDojo environments ship every task's objects) before the robot settles. Each
``Condition`` lists the steps that make it succeed; ``tasks/monitor.py`` scores them.

Frames: "left/right" and "near/far" are taken in the robot's authored spawn frame (the
direction the robot faces at reset), i.e. left/right of the ego camera image at reset.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Move:
    """Put free body ``obj`` on ``support`` (a TOPS surface / BASES container name).

    ``at`` = (forward, left) offset in metres in the support's footprint, robot spawn frame,
    relative to the footprint centre; None keeps the object's current position.
    """

    obj: str
    support: str
    at: tuple[float, float] | None = None
    inside: bool = False


@dataclass(frozen=True)
class Step:
    """One subgoal.

    kind:
      on      obj rests on the top of surface ``target`` (optionally only its ``half``),
              released by the robot and slow
      in      obj rests inside container ``target`` (on its floor geom, below the rim),
              released and slow
      via     obj centre passes through the axis-aligned box ``region`` (event)
      native  the mother task's official outcome verdict is SUCCESS (latched)
      open    hinge/slide joint ``obj`` moved at least ``amount`` from its reset value
    half: "left" | "right" | "near" | "far" | "" (whole surface)
    """

    kind: str
    obj: str = ""
    target: str = ""
    half: str = ""
    region: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None
    amount: float = 0.0
    final: bool = True

    @property
    def key(self) -> str:
        return f"{self.kind}:{self.obj}:{self.target}:{self.half}:{self.region}:{self.amount:g}"


@dataclass(frozen=True)
class Condition:
    instruction: str
    steps: tuple[Step, ...]
    ordered: bool = False
    keep: tuple[str, ...] = ()  # free bodies that must stay within 3 cm of their reset pose


@dataclass(frozen=True)
class Scene:
    group: str  # e.g. HD-RB-H02-01
    base_task: str  # public mother task id (H01..I10)
    split: str  # semantic | spatial | rebind | motion | composition
    factor: str
    conditions: dict[str, Condition]
    moves: tuple[Move, ...] = ()
    prior: str = ""  # what the training demos of the mother task do
    objects: tuple[str, ...] = ()  # free bodies scored for reset validity
    notes: str = ""
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    embodiment: str = "g1_dex3"  # g1_dex3 (Main, 78-D actions) | g1_wuji (S01-S04, 104-D)

    @property
    def task(self) -> str:
        return "hd_" + self.group.removeprefix("HD-").lower().replace("-", "_")

    def all_steps(self) -> list[Step]:
        seen = {}
        for cond in self.conditions.values():
            for s in cond.steps:
                seen.setdefault(s.key, s)
        return list(seen.values())

    def scored_objects(self) -> tuple[str, ...]:
        names = list(self.objects)
        for cond in self.conditions.values():
            for s in cond.steps:
                if s.kind in ("on", "in", "via") and s.obj not in names and "*" not in s.obj:
                    names.append(s.obj)
            for k in cond.keep:
                if k not in names:
                    names.append(k)
        for mv in self.moves:
            if mv.obj not in names and "*" not in mv.obj:
                names.append(mv.obj)
        return tuple(names)


@dataclass(frozen=True)
class Official:
    """One official Main task used as a Standard entry."""

    task: str  # public id
    internal: str  # runtime id used by the outcome rules
    instruction: str
    scene: str
    goal: str  # how the check_task solver constructs a goal state
    objects: tuple[str, ...] = ()  # rule bindings (object first)
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
