"""Private checkpoints of a live PandaOmron disturbance and its control state."""

from copy import deepcopy

import mujoco
import numpy as np

MASK = mujoco.mjtState.mjSTATE_INTEGRATION
OBS_FIELDS = (
    "_enabled",
    "_active",
    "_time_since_last_sample",
    "_current_delay",
    "_current_observed_value",
    "_sampled",
)


def capture(adapter):
    env = adapter.env
    robot = env.robots[0]
    controller = robot.composite_controller
    model = env.sim.model._model
    integration = np.empty(mujoco.mj_stateSize(model, MASK))
    mujoco.mj_getState(model, env.sim.data._data, integration, MASK)
    # Do not serialize shared MuJoCo handles. The same-seed reset reconstructs the model.
    parts = {
        name: {k: v for k, v in vars(part).items() if k != "sim"}
        for name, part in controller.part_controllers.items()
    }
    return deepcopy(
        {
            "physical": env.sim.get_state().flatten(),
            "integration": integration,
            "task": type(env).__name__,
            "entry_id": adapter.entry.entry_id,
            "seed": adapter.seed,
            "variant": adapter.disturbance.record["version"],
            "disturbance": adapter.disturbance.snapshot(),
            "rng": env.rng.bit_generator.state,
            "env_clock": (env.timestep, env.cur_time, env.done),
            "last_reward": adapter._step_success,
            "part_controllers": parts,
            "applied_actions": controller._applied_action_dict,
            "grippers": {k: g.current_action for k, g in robot.gripper.items()},
            "robot_buffers": {k: v for k, v in vars(robot).items() if k.startswith("recent_")},
            "observables": {
                k: {a: getattr(o, a) for a in OBS_FIELDS} for k, o in env._observables.items()
            },
            "observation_cache": env._obs_cache,
        }
    )


def restore(adapter, saved):
    env = adapter.env
    audit = getattr(adapter.disturbance, "record", {})
    target = (type(env).__name__, adapter.entry.entry_id, adapter.seed, audit.get("version"))
    if target != (saved["task"], saved["entry_id"], saved["seed"], saved["variant"]):
        raise ValueError(
            "Cannot restore a disturbance checkpoint from a different scene or version"
        )
    state = deepcopy(saved)
    robot = env.robots[0]
    controller = robot.composite_controller
    model, data = env.sim.model._model, env.sim.data._data
    mujoco.mj_setState(model, data, state["integration"], MASK)
    env.sim.forward()
    # Forward dynamics updates solver warm starts; reinstate the saved integration inputs.
    mujoco.mj_setState(model, data, state["integration"], MASK)
    env.timestep, env.cur_time, env.done = state["env_clock"]
    adapter._step_success = state["last_reward"]
    adapter.disturbance.restore(state["disturbance"])
    env.rng.bit_generator.state = state["rng"]
    for name, params in state["part_controllers"].items():
        vars(controller.part_controllers[name]).update(params)
    controller._applied_action_dict = state["applied_actions"]
    for name, action in state["grippers"].items():
        robot.gripper[name].current_action = action
    vars(robot).update(state["robot_buffers"])
    for name, fields in state["observables"].items():
        vars(env._observables[name]).update(fields)
    env._obs_cache = state["observation_cache"]
