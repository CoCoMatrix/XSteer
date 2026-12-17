"""Scene and success specifications for the RoboLab benchmark tasks.

This module does not import the simulator. A scene names one RoboLab scene file (.usda) and the
official RoboLab task it derives from; its conditions are the mutually exclusive instructions of
one counterfactual group. tasks/scene_env.py builds the scene in Isaac Lab, tasks/monitor.py
scores a condition with RoboLab's own predicates (robolab.core.task.conditionals).

Frames follow RoboLab: x points away from the robot base, y to the robot's left, z up.
"Left" and "right" in every instruction mean the robot's left and right, which is also the
left and right of the over-the-shoulder camera image (the camera sits behind the robot).
"""

from __future__ import annotations

from dataclasses import dataclass, field

# Step kinds and the RoboLab predicate that scores each one.
KINDS = {
    "in": "object_in_container",  # obj inside an open-top target (bin, bowl, crate, mug, pot)
    "on": "object_on_top",  # obj supported on the top surface of target (plate, box, block)
    "left": "object_left_of",  # obj on the table, left of target
    "right": "object_right_of",
    "front": "object_in_front_of",  # closer to the robot than target
    "behind": "object_behind",
    "out": "object_outside_of_and_on_surface",  # obj out of target and resting on the table
}


@dataclass(frozen=True)
class Step:
    kind: str
    obj: str
    target: str
    text: str = ""  # subtask wording for the reference plan; derived from kind if empty

    @property
    def key(self) -> str:
        return f"{self.kind}:{self.obj}:{self.target}"


@dataclass(frozen=True)
class Condition:
    instruction: str
    steps: tuple[Step, ...]
    # Steps that must be false at the end: the habit or a peer condition's goal.
    forbid: tuple[Step, ...] = ()
    ordered: bool = False  # steps must first hold in the listed order


@dataclass(frozen=True)
class Scene:
    group: str  # counterfactual group id, unique
    usda: str  # RoboLab scene file under assets/scenes
    base_task: str  # official RoboLab task the group derives from
    split: str
    factor: str
    conditions: dict[str, Condition]
    design_note: str = ""
    tags: tuple[str, ...] = field(default=())

    @property
    def task(self) -> str:
        """Environment key: one Isaac Lab env per scene file, shared by its groups."""
        return "robolab_" + self.usda.removesuffix(".usda")


def S(kind: str, obj: str, target: str, text: str = "") -> Step:
    return Step(kind, obj, target, text)


def C(instruction: str, *steps: Step, forbid=(), ordered: bool = False) -> Condition:
    return Condition(instruction, tuple(steps), tuple(forbid), ordered)
