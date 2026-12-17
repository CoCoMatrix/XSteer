"""Versioned, one-shot disturbances on native RoboCasa365 tasks."""

from contextlib import contextmanager
from copy import deepcopy

import numpy as np

from .nd_events import FIXTURES, Monitor, observe, pulse

TAG = "disturbance:rc-nd-v2"
CABINET = "PickPlaceCounterToCabinet"
MUG = "CoffeeSetupMug"
# Maximum closing force (N) or torque (N m), and number of 20 Hz control ticks.
CLOSING_PULSES = {"OpenDrawer": (52.0, 8), "OpenMicrowave": (8.0, 10)}


@contextmanager
def added_force(array, index, force):
    previous = array[index].copy()
    array[index] = previous + force
    try:
        yield
    finally:
        array[index] = previous


class DisturbanceV2:
    """Observe physical consequences independently of pulse eligibility and native success."""

    def __init__(self, env, task):
        if task not in (*CLOSING_PULSES, MUG, CABINET):
            raise ValueError(f"No round-two disturbance for {task}")
        self.env = env
        self.task = task
        self.last = observe(env, task)
        self.monitor = Monitor(task, self.last)
        self.clear_ticks = 0
        self.clearance_pairs = []
        if task == "OpenMicrowave":
            model = env.sim.model
            door = [
                i
                for i, name in enumerate(model.geom_names)
                if name
                and name.startswith(env.fxtr.name + "_")
                and ("handle" in name or "door" in name)
                and (model.geom_contype[i] or model.geom_conaffinity[i])
            ]
            fingers = [
                model.geom_name2id(name) for name in env.robots[0].gripper["right"].contact_geoms
            ]
            self.clearance_pairs = [(a, b) for a in door for b in fingers]
            if not self.clearance_pairs:
                raise ValueError("Microwave door or gripper collision geometry missing")
        self.initial_q = {
            k: float(env.sim.data.get_joint_qpos(k)) for k in self.last.get("opening", {})
        }
        self.eligible = None
        self.target = None
        self.trigger_step = None
        self.remaining = 0
        self.before = None
        self.direction = None
        self.regressed_ticks = 0
        self.record = dict(
            version=TAG,
            trigger_eligible=False,
            perturbation_triggered=False,
            perturbation_effective=False,
            local_failure_confirmed=False,
            recoverable=None,
            stage_recovered=False,
            native_success=False,
            perturbation_step=None,
            failure_step=None,
            recovery_step=None,
            pulse_steps=0,
            peak_regression=0.0,
            measurement_unit="opening_fraction" if task in FIXTURES else "m",
        )

    def audit(self):
        return deepcopy(self.record)

    def snapshot(self):
        return deepcopy({k: v for k, v in vars(self).items() if k != "env"})

    def restore(self, state):
        if state["task"] != self.task:
            raise ValueError("Disturbance snapshot task mismatch")
        vars(self).update(deepcopy(state))

    def _start(self):
        self.target = self.eligible
        self.trigger_step = self.env.timestep + 1
        self.before = deepcopy(self.last)
        self.record.update(perturbation_triggered=True, perturbation_step=self.trigger_step)
        if self.task in FIXTURES:
            self.remaining = CLOSING_PULSES[self.task][1]
        elif self.task == MUG:
            self.remaining = 3
            body = self.env.obj_body_id[self.target]
            data = self.env.sim.data
            tcp = data.site_xpos[self.env.robots[0].eef_site_id["right"]]
            vector = data.body_xpos[body, :2] - tcp[:2]
            length = np.linalg.norm(vector)
            self.direction = vector / length if length > 1e-6 else np.array([1.0, 0.0])
        else:
            self.remaining = 3
        self.record["target"] = self.target
        self.record["before"] = deepcopy(self.before)
        self.record["effect_window"] = []

    def _act(self, action):
        env = self.env
        model, data = env.sim.model, env.sim.data
        if self.task == CABINET:
            # Keep the three-step gripper command and lift trigger from the first pilot.
            with pulse(env, self.task, self.target, action, {}) as applied:
                return env.step(applied)
        if self.task in FIXTURES:
            dof = model.get_joint_qvel_addr(self.target)
            opening = self.last["opening"][self.target]
            before = self.before["opening"][self.target]
            q = data.get_joint_qpos(self.target)
            fraction = max(0.05, before - 0.22)
            travel = (q - self.initial_q[self.target]) / max(opening, 0.01)
            desired = self.initial_q[self.target] + fraction * travel
            microwave = self.task == "OpenMicrowave"
            max_speed = 2.0 if microwave else 0.55
            damping = 50.0 if microwave else 170.0
            max_force = CLOSING_PULSES[self.task][0]
            velocity = np.clip(8.0 * (desired - q), -max_speed, max_speed)
            force = np.clip(damping * (velocity - data.qvel[dof]), -max_force, max_force)
            with added_force(data.qfrc_applied, dof, force):
                return env.step(action)
        body = env.obj_body_id[self.target]
        # Scale by body mass; different mug assets should receive similar acceleration.
        mass = model.body_subtreemass[body]
        force = min(0.45, 12.5 * mass) * self.direction
        # Pushing below the centre of mass limits tipping at the counter contact.
        z = max(-0.035, self.env.objects[self.target].bottom_offset[2] * 0.65)
        wrench = np.array([*force, 0.0, -z * force[1], z * force[0], 0.0])
        with added_force(data.xfrc_applied[body], slice(None), wrench):
            return env.step(action)

    def _outcome(self, state, tick):
        task = self.task
        elapsed = tick - self.trigger_step
        within = elapsed <= 12
        if task in FIXTURES:
            opening = state["opening"][self.target]
            before = self.before["opening"][self.target]
            loss = before - opening
            regressed = loss >= 0.15
            effective = loss >= 0.05
            regained = opening >= before
        else:
            obj = state["objects"][self.target]
            before = self.before["objects"][self.target]
            pos = np.array(obj["pos"])
            old = np.array(before["pos"])
            if task == MUG:
                loss = float(np.linalg.norm(pos[:2] - old[:2]))
                effective = loss >= 0.02
                from robocasa.utils import object_utils as OU

                on_counter = OU.check_obj_fixture_contact(self.env, self.target, self.env.counter)
                regressed = (
                    effective
                    and on_counter
                    and not obj["held"]
                    and not obj["at_goal"]
                    and obj["distance"] >= before["distance"] + 0.012
                )
                regained = obj["held"]
                if loss >= 0.035:
                    self.remaining = 0
            else:
                loss = max(0.0, old[2] - pos[2])
                effective = not obj["held"] and not obj["at_goal"]
                regressed = effective
                regained = obj["at_goal"] or (
                    obj["held"]
                    and pos[2] >= self.monitor.initial["objects"][self.target]["pos"][2] + 0.04
                )
        if within:
            self.record["effect_window"].append({"step": tick, "state": deepcopy(state)})
            self.record["peak_regression"] = max(self.record["peak_regression"], float(loss))
            self.record["perturbation_effective"] |= bool(effective)
            self.regressed_ticks = self.regressed_ticks + 1 if regressed else 0
            if self.regressed_ticks >= 2 and self.record["failure_step"] is None:
                self.record.update(
                    local_failure_confirmed=True, failure_step=tick, failure_state=deepcopy(state)
                )
        failure = self.record["failure_step"]
        if (
            failure
            and tick > failure
            and not self.remaining
            and regained
            and not self.record["stage_recovered"]
        ):
            self.record.update(
                stage_recovered=True,
                recovery_step=tick,
                recoverable=True,
                recovery_state=deepcopy(state),
            )

    def step(self, action):
        if self.target is None and self.eligible is not None:
            self._start()
        if self.remaining:
            result = self._act(action)
            self.remaining -= 1
            self.record["pulse_steps"] += 1
        else:
            result = self.env.step(action)
        self.last = observe(self.env, self.task)
        self.eligible, _ = self.monitor.update(self.last)
        if self.task == "OpenMicrowave" and self.target is None:
            # A gap of one frame at a handle is commonly contact chatter.
            # Wait for the hand to leave the door before releasing the closing load.
            import mujoco

            sim = self.env.sim
            clear = (
                self.eligible is not None
                and not bool(result[1])
                and all(
                    mujoco.mj_geomDistance(sim.model._model, sim.data._data, a, b, 0.05, None)
                    >= 0.04
                    for a, b in self.clearance_pairs
                )
            )
            self.clear_ticks = self.clear_ticks + 1 if clear else 0
            if self.clear_ticks < 3:
                self.eligible = None
        if self.eligible is not None:
            self.record["trigger_eligible"] = True
        if self.trigger_step is not None:
            self._outcome(self.last, self.env.timestep)
        self.record["native_success"] = bool(result[1])
        return result
