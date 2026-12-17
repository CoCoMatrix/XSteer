"""Recreate surveyed scenes and execute their legal pre-task action prefixes."""

import gzip
import json
import os
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np


def assets() -> Path:
    """The Iterate task package's private inputs for this profile (docs/specs/iterate.md, Inputs),
    set by scripts/iterate.py; examples/ next to this file otherwise."""
    return Path(os.environ.get("XSTEER_ITERATE_ASSETS") or Path(__file__).parent / "examples")


def demo_key(entry, seed):
    if entry.entry_id in {"RC-P2", "RC-P-B"}:
        return entry.base_task, 0
    return entry.base_task, seed


def restore_held(env, physical, prefix, name):
    """Restore a whole legal rollout state and reproduce the Panda's incremental finger target."""
    sim = env.sim
    sim.set_state_from_flattened(physical)
    sim.forward()
    robot = env.robots[0]
    robot.composite_controller.reset()
    fingers = robot.gripper["right"]
    fingers.current_action = np.zeros(2)
    for command in prefix[:, 6]:
        fingers.format_action([command])
    # Maintain the recorded target while confirming the load survives gravity.
    hold = np.zeros(env.action_dim)
    hold[-1] = -1
    for _ in range(5):
        env.step(hold)
    if not env._check_grasp(robot.gripper, env.objects[name]):
        raise RuntimeError(f"Recorded {name} grasp did not survive the hold")


def prepare(env, entry, seed, cameras):
    task, episode = demo_key(entry, seed)
    with np.load(assets() / "ep_demos" / f"{task}_{episode}.npz") as recording:
        meta = json.loads(str(recording["meta"]))
        env.set_ep_meta(meta)
        env.reset()
        xml = ET.fromstring(gzip.decompress(recording["model"].tobytes()))
        for flag in xml.findall(".//flag"):
            flag.attrib.pop("sleep", None)
        for name in ("rc_block", "rc_support", "ep_insert"):
            prop = env.model.worldbody.find(f"body[@name='{name}']")
            if prop is not None:
                xml.find("worldbody").append(prop)
        env.reset_from_xml_string(env.edit_model_xml(ET.tostring(xml, encoding="unicode")))
        env.sim.set_state_from_flattened(recording["initial"])
        env.sim.forward()
        native = recording["native"]
    end = 0
    if task == "LoadPreparedFood":
        end = 225
    if task == "DeliverStraw":
        end = 485
    if task == "PickPlaceCabinetToCounter":
        end = int(np.flatnonzero(native[:, 6] > 0)[0]) + 15
    if end:
        for c in cameras:
            env._observables[c + "_image"].set_enabled(False)
        try:
            for action in native[:end]:
                env.step(action)
            name = {"DeliverStraw": "straw", "LoadPreparedFood": "tupperware"}.get(task, "obj")
            if not env._check_grasp(env.robots[0].gripper, env.objects[name]):
                raise RuntimeError(f"{task} episode {episode} prefix ended without a stable grasp")
        finally:
            for c in cameras:
                env._observables[c + "_image"].set_enabled(True)
    return env._get_observations(force_update=True)


def reset_stage(adapter, entry, seed):
    food_demo = entry.entry_id == "RC-P-B" and seed == 4
    if "stage1:demo" in entry.factor_tags or food_demo:
        obs = prepare(adapter.env, entry, seed, adapter.capabilities.cameras)
    else:
        obs = adapter.env.reset()
    if entry.entry_id == "RC-P-B" and not food_demo:
        source = assets() / "ep_starts" / f"prepared_food_{seed}.npz"
        with np.load(source) as recording:
            restore_held(adapter.env, recording["physical"], recording["native"], "tupperware")
        obs = adapter.env._get_observations(force_update=True)
    if entry.entry_id == "RC-E-Slot":
        from .ep_plate import prepare_plate

        cameras = [adapter.env._observables[c + "_image"] for c in adapter.capabilities.cameras]
        for camera in cameras:
            camera.set_enabled(False)
        try:
            prepare_plate(adapter, seed)
        finally:
            for camera in cameras:
                camera.set_enabled(True)
        obs = adapter.env._get_observations(force_update=True)
    return obs
