"""Read-only per-tick metrics for private policy source evidence."""

import hashlib
import json

import numpy as np


def _hash(value):
    def convert(obj):
        if isinstance(obj, set):
            return sorted(obj)
        return np.asarray(obj).tolist()

    encoded = json.dumps(value, sort_keys=True, default=convert, allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def disturbance_state(disturbance):
    if disturbance is None:
        return None
    state = {k: v for k, v in vars(disturbance).items() if k not in ("env", "monitor")}
    monitor = getattr(disturbance, "monitor", None)
    if monitor is not None:
        state["monitor"] = vars(monitor)
    return state


def recovery_metrics(adapter):
    """Keep ground-truth task progress in the private replay for history trials."""
    from .nd_events import observe

    task = adapter.entry.base_task
    if task != adapter.entry.task or task not in {
        "OpenDrawer",
        "OpenMicrowave",
        "CoffeeSetupMug",
        "PickPlaceCounterToCabinet",
    }:
        return {}
    env = adapter.env
    state = observe(env, task)
    metrics = {
        "native_success_now": np.bool_(env._check_success()),
        "simulator_tick": np.int32(env.timestep),
    }
    if "opening" in state:
        ((joint, opening),) = state["opening"].items()
        metrics.update(stage_joint_name=np.bytes_(joint), stage_opening=np.float64(opening))
    else:
        obj = state["objects"]["obj"]
        if getattr(adapter, "_nd_initial_object_z", None) is not None:
            metrics["stage_initial_object_z"] = np.float64(adapter._nd_initial_object_z)
        metrics.update(
            stage_held=np.bool_(obj["held"]),
            stage_at_goal=np.bool_(obj["at_goal"]),
            stage_object_xyz=np.asarray(obj["pos"], dtype=np.float64),
            stage_gripper_distance=np.float64(obj["distance"]),
        )
    if task == "CoffeeSetupMug":
        held_geoms = [
            *env.objects["obj"].contact_geoms,
            *env.robots[0].gripper["right"].contact_geoms,
        ]
        metrics["cup_hand_machine_contact"] = np.bool_(
            env.check_contact(held_geoms, env.coffee_machine.contact_geoms)
        )
    disturbance = adapter.disturbance
    if disturbance is not None and hasattr(disturbance, "record"):
        record = disturbance.record
        metrics.update(
            perturbation_tick=np.int32(disturbance.trigger_step or 0),
            disturbance_failure_tick=np.int32(record["failure_step"] or 0),
            remaining_pulse=np.int32(disturbance.remaining),
            perturbation_effective=np.bool_(record["perturbation_effective"]),
            local_failure_confirmed=np.bool_(record["local_failure_confirmed"]),
            disturbance_sha256=np.bytes_(_hash(disturbance_state(disturbance))),
        )
        if "opening" in state:
            value = np.nan if disturbance.before is None else disturbance.before["opening"][joint]
            metrics["disturbance_pre_opening"] = np.float64(value)
    return metrics
