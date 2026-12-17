"""Task progress signals and one-shot physical interventions for RoboCasa365."""

from contextlib import contextmanager

import numpy as np

TASKS = (
    "OpenDrawer",
    "PickPlaceCounterToCabinet",
    "CoffeeSetupMug",
    "OpenMicrowave",
    "LoadCondimentsInFridge",
)
FIXTURES = {"OpenDrawer": "drawer", "OpenMicrowave": "fxtr"}
# First-pass settings in control steps, SI force / torque units.
PULSES = {
    "OpenDrawer": (3, 12.0),
    "OpenMicrowave": (3, 2.0),
    "CoffeeSetupMug": (1, 1.5),
    "PickPlaceCounterToCabinet": (3, -1.0),
    "LoadCondimentsInFridge": (3, -1.0),
}


def observe(env, task):
    from robocasa.utils import object_utils as OU

    if task in FIXTURES:
        fixture = getattr(env, FIXTURES[task])
        opening = (
            fixture.get_joint_state(env, fixture.door_joint_names)
            if task == "OpenMicrowave"
            else fixture.get_door_state(env=env)
        )
        # Procedural drawers expose "door" to the task and a named slide
        # joint to MuJoCo. Keep the task's own normalization.
        if task == "OpenDrawer" and set(opening) == {"door"}:
            (joint,) = fixture.door_joint_names
            opening = {joint: opening["door"]}
        return {"opening": {k: float(v) for k, v in opening.items()}}
    names = ("condiment1", "condiment2") if task == "LoadCondimentsInFridge" else ("obj",)
    tcp = env.sim.data.site_xpos[env.robots[0].eef_site_id["right"]]
    objects = {}
    for name in names:
        pos = env.sim.data.body_xpos[env.obj_body_id[name]]
        if task == "CoffeeSetupMug":
            at_goal = env.coffee_machine.check_receptacle_placement_for_pouring(env, name)
        elif task == "PickPlaceCounterToCabinet":
            at_goal = OU.obj_inside_of(env, name, env.cab)
        else:
            at_goal = env.fridge.check_rack_contact(
                env, name, compartment="fridge", rack_index=env.target_rack_index
            )
        objects[name] = dict(
            pos=pos.tolist(),
            held=bool(OU.check_obj_grasped(env, name)),
            distance=float(np.linalg.norm(tcp - pos)),
            at_goal=bool(at_goal),
        )
    return {"objects": objects}


class Monitor:
    def __init__(self, task, initial):
        self.task = task
        self.previous = initial
        self.initial = initial
        self.peak = dict(initial.get("opening", {}))
        self.held_steps = {}
        self.lifted = set()
        self.missed = set()

    def update(self, state):
        """Return an eligible pulse target and candidate failure transitions."""
        events = []
        target = None
        for joint, opening in state.get("opening", {}).items():
            self.peak[joint] = max(self.peak[joint], opening)
            if self.peak[joint] - opening >= 0.15:
                events.append(["opening_lost", joint])
                self.peak[joint] = opening
            if opening >= 0.35:
                target = joint
        for name, obj in state.get("objects", {}).items():
            old = self.previous["objects"][name]
            self.held_steps[name] = self.held_steps.get(name, 0) + 1 if obj["held"] else 0
            lifted = obj["pos"][2] - self.initial["objects"][name]["pos"][2] >= 0.04
            if self.held_steps[name] >= 3 and lifted:
                self.lifted.add(name)
                if (
                    self.task != "CoffeeSetupMug"
                    and not obj["at_goal"]
                    and (
                        self.task != "LoadCondimentsInFridge"
                        or any(
                            other["at_goal"]
                            for key, other in state["objects"].items()
                            if key != name
                        )
                    )
                ):
                    target = name
            if not obj["held"] and name in self.lifted:
                self.lifted.remove(name)
                if not obj["at_goal"]:
                    events.append(["released_outside_goal", name])
            if old["at_goal"] and not obj["at_goal"]:
                events.append(["placement_lost", name])
            if self.task == "CoffeeSetupMug":
                if not obj["held"] and not obj["at_goal"] and obj["distance"] <= 0.10:
                    self.missed.add(name)
                    target = name
                if obj["held"]:
                    self.missed.discard(name)
                if name in self.missed and obj["distance"] >= 0.16:
                    self.missed.remove(name)
                    events.append(["approached_then_withdrew_empty", name])
        self.previous = state
        return target, events


@contextmanager
def pulse(env, task, target, action, initial_joint):
    """Only change one force component or one gripper command for this step."""
    _, strength = PULSES[task]
    if task in FIXTURES:
        model, data = env.sim.model, env.sim.data
        q = data.get_joint_qpos(target)
        array, index = data.qfrc_applied, model.get_joint_qvel_addr(target)
        force = strength * np.sign(initial_joint[target] - q)
    elif task == "CoffeeSetupMug":
        array, index = env.sim.data.xfrc_applied[env.obj_body_id[target]], 0
        force = strength
    else:
        modified = action.copy()
        modified[6] = strength
        yield modified
        return
    previous = float(array[index])
    array[index] = previous + force
    try:
        yield action
    finally:
        array[index] = previous


class Disturbance:
    """Advance the pilot's one-shot pulse using post-action physical observations."""

    def __init__(self, env, task):
        self.task = task
        self.env = env
        state = observe(env, task)
        self.monitor = Monitor(task, state)
        self.initial_joint = {
            k: float(env.sim.data.get_joint_qpos(k)) for k in state.get("opening", {})
        }
        self.eligible = self.target = self.trigger_step = None
        self.remaining = 0

    def step(self, action):
        if self.target is None and self.eligible is not None:
            self.target = self.eligible
            self.trigger_step = self.env.timestep + 1
            self.remaining = PULSES[self.task][0]
        if self.remaining:
            with pulse(self.env, self.task, self.target, action, self.initial_joint) as applied:
                result = self.env.step(applied)
            self.remaining -= 1
        else:
            result = self.env.step(action)
        self.eligible, _ = self.monitor.update(observe(self.env, self.task))
        return result
