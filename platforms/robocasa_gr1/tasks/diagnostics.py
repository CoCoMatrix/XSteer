"""Construct supported simulator states for task predicate checks."""

import itertools

import numpy as np
from robocasa.utils import object_utils as OU

from .catalog import HOME
from .common import has_upward_contact, move, pose


def park_arms(env):
    # Retract out to the sides so the hands clear the table and its fixtures.
    for side, sign in (("l", 1), ("r", -1)):
        targets = {
            "shoulder_pitch": 0.0,
            "shoulder_roll": sign * 1.2,
            "shoulder_yaw": 0.0,
            "elbow_pitch": -0.7,
            "wrist_yaw": 0.0,
            "wrist_roll": 0.0,
            "wrist_pitch": 0.0,
        }
        for joint, target in targets.items():
            name = f"robot0_{side}_{joint}"
            env.sim.data.set_joint_qpos(name, target)
            env.sim.data.set_joint_qvel(name, 0.0)
    env.sim.forward()
    env.update_state()


def grasp_state(env, name, side="left"):
    """Find a diagnostic pose touching native thumb and finger contact groups."""
    gripper = env.robots[0].gripper[side]
    left = gripper.important_geoms["left_fingerpad"]
    right = gripper.important_geoms["right_fingerpad"]
    for a, b in itertools.product(left, right):
        center = (
            env.sim.data.geom_xpos[env.sim.model.geom_name2id(a)]
            + env.sim.data.geom_xpos[env.sim.model.geom_name2id(b)]
        ) / 2
        for offset in ((0, 0, 0), (0, 0, 0.02), (0, 0, -0.02), (0.02, 0, 0), (-0.02, 0, 0)):
            move(env, name, center + offset, [1, 0, 0, 0])
            if env._check_grasp(gripper=gripper, object_geoms=env.objects[name]):
                env.record_grasps()
                return True
    return False


def into_fixture(env, name, fixture, offset=0.0, depth=0.5, floor_only=False):
    env.update_state()
    p0, px, py, pz = map(np.asarray, fixture.get_int_sites(relative=False))
    obj = env.objects[name]
    p = p0 + 0.5 * (px - p0) + depth * (py - p0)
    p[0] += offset
    upright = np.array([1.0, 0, 0, 0])
    sideways = np.array([np.sqrt(0.5), 0, np.sqrt(0.5), 0])
    orientations = (upright, sideways)
    if "drawer" in fixture.name and obj.top_offset[2] - obj.bottom_offset[2] > (pz - p0)[2] - 0.015:
        orientations = (sideways, upright)
    for q in orientations:
        points = obj.get_bbox_points(trans=np.zeros(3), rot=q[[1, 2, 3, 0]])
        bottom = min(v[2] for v in points)
        top = max(v[2] for v in points)
        if top - bottom > (pz - p0)[2]:
            continue
        height = p0[2] - bottom
        for z in np.linspace(height + 0.015, height - 0.025, 45):
            p[2] = z
            move(env, name, p, q)
            if not OU.obj_inside_of(env, name, fixture, partial_check=True):
                continue
            supported = (
                has_upward_contact(env, obj, fixture)
                if floor_only
                else env.check_contact(obj, fixture)
            )
            if supported:
                return


def into_container(env, name, container, offset=0.0, site=None, yaw=0.0, xy=None):
    q = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    rec = env.objects[container]
    if rec.spawns:
        spawn = rec.spawns[site] if site is not None else rec.spawns[0]
        idx = env.sim.model.geom_name2id(spawn.get("name"))
        center = env.sim.data.geom_xpos[idx]
        size = env.sim.model.geom_size[idx]
        half_height = size[1] if spawn.get("type") == "cylinder" else size[2]
        span_x, span_y = (size[0], size[0]) if spawn.get("type") == "cylinder" else size[:2]
        rotation = env.sim.data.geom_xmat[idx].reshape(3, 3)
        for x, y in ((0, 0), (0.35, 0), (-0.35, 0), (0, 0.35), (0, -0.35)):
            p = center + rotation @ [x * span_x, y * span_y, -half_height]
            p[0] += offset
            bottom = p[2] - env.objects[name].bottom_offset[2]
            for z in np.linspace(bottom + 0.045, bottom - 0.045, 100):
                p[2] = z
                move(env, name, p, q)
                if (
                    env.check_contact(rec, env.objects[name])
                    and OU.check_obj_in_receptacle(env, name, container, spawn_regions=[spawn])
                    and (site is None or rec.closest_spawn_id(env, env.objects[name]) == site)
                    and not OU.check_obj_fixture_contact(env, name, env.counter)
                ):
                    return
    else:
        rotation = env.sim.data.body_xmat[env.obj_body_id[container]].reshape(3, 3)
        p = pose(env, container)[:3] + rotation @ [offset, 0, 0]
        if xy is not None:
            p[:2] = xy
        bottom = p[2] + rec.bottom_offset[2] - env.objects[name].bottom_offset[2]
        top = p[2] + rec.top_offset[2] - env.objects[name].bottom_offset[2] + 0.002
        # Find real collision contact inside receptacle. Do not drop the entire
        # scene through robot teleportation dynamics in a predicate-only solve.
        for z in np.linspace(top, bottom, 160):
            p[2] = z
            move(env, name, p, q)
            if OU.check_obj_in_receptacle(
                env, name, container
            ) and not OU.check_obj_fixture_contact(env, name, env.counter):
                break


def solve(adapter, entry):
    env = adapter.env
    spec = getattr(env, "spec", {"split": "novel"})
    kind = spec["split"]
    if kind == "motion" and env.required_hand and not grasp_state(env, "obj", env.required_hand):
        env.sim.forward()
        env.update_state()
        return
    park_arms(env)
    if kind in ("semantic", "spatial"):
        solve_selection(adapter, entry, spec["mode"])
        return
    if kind in ("rebind", "composition"):
        solve_fixture_tasks(adapter, entry, spec)
        return
    if kind == "motion":
        f = getattr(env, spec["destinations"][0])
        close_fixture(env, f)
        into_fixture(env, "obj", f)
    else:
        if hasattr(env, "NUM_OBJECTS") and "obj_0" in env.objects:
            for i in range(env.NUM_OBJECTS):
                into_container(env, f"obj_{i}", "container", (i - 1) * 0.075)
            settle(adapter, steps=45)
            return
        elif getattr(env, "target_site_id", None) is not None:
            into_container(env, "obj", "obj_container", site=env.target_site_id)
            settle(adapter, steps=40)
            return
        elif env.target_container is None:
            p = np.array(env.counter.pos)
            p[1] -= 0.22
            p[2] += env.counter.size[2] / 2 - env.objects["obj"].bottom_offset[2] + 0.002
            top = p[2]
            for z in np.linspace(top, top - 0.04, 120):
                p[2] = z
                move(env, "obj", p, [1, 0, 0, 0])
                if OU.check_obj_fixture_contact(env, "obj", env.counter):
                    break
    settle(adapter)


def solve_fixture_tasks(adapter, entry, spec):
    env = adapter.env
    initial = adapter.get_state()
    for attempt, depth in enumerate((0.5, 0.5, 0.65, 0.35)):
        if attempt:
            adapter.set_state(initial)
        retry = attempt > 0
        if spec["split"] == "rebind":
            kind = spec["destinations"][0 if env.variant == "A" else 1]
            fixture = env.targets[kind]
            close_fixture(env, fixture, zero_velocity=retry)
            into_fixture(env, spec["objects"][0], fixture, depth=depth, floor_only=retry)
        else:
            place_in_order(env, spec, depth, retry)
        settle(adapter)
        if adapter.check_success(entry)["success"]:
            return


def place_in_order(env, spec, depth, retry):
    for event in env.monitor.order:
        verb, name = event.split("_", 1)
        if verb == "place":
            fixture = env.targets[HOME[name]]
            into_fixture(env, name, fixture, fixture_offset(spec, name), depth, retry)
        else:
            fixture = env.targets[name]
            close_fixture(env, fixture, zero_velocity=retry)
            for item in spec["objects"]:
                if HOME[item] == name:
                    into_fixture(env, item, fixture, fixture_offset(spec, item), depth, retry)
        env.monitor.observe(env.active_events())


def solve_selection(adapter, entry, mode):
    env = adapter.env
    if mode == "region":
        x = np.mean(env.marker_x) if env.variant == "A" else env.marker_x[0] - 0.035
        attempts = [
            (0.0, 0.0, env.region_origin + env.region_axes.T @ [x + dx, dy])
            for dx, dy in ((0.0, 0.0), (0.01, 0.0), (0.0, 0.02), (0.0, -0.02))
        ]
    elif mode == "middle":
        attempts = [(0.0, yaw, None) for yaw in (0.0, np.pi / 2, -np.pi / 2)]
    else:
        attempts = [(offset, 0.0, None) for offset in (0.0, -0.03, 0.03)]

    initial = adapter.get_state()
    for i, (offset, yaw, xy) in enumerate(attempts):
        if i:
            adapter.set_state(initial)
        into_container(env, env.selected, env.goal, offset=offset, yaw=yaw, xy=xy)
        settle(adapter)
        if adapter.check_success(entry)["success"]:
            return


def settle(adapter, steps=25):
    adapter.env.sim.forward()
    adapter.env.update_state()
    hold = adapter.noop_action()
    for _ in range(steps):
        adapter._advance(hold)


def close_fixture(env, fixture, zero_velocity=False):
    fixture.set_door_state(min=0, max=0, env=env, rng=env.rng)
    if zero_velocity:
        for name in fixture.joints:
            env.sim.data.set_joint_qvel(name, 0.0)
    env.sim.forward()
    env.update_state()


def fixture_offset(spec, obj):
    if len(spec["destinations"]) > 1:
        return 0
    return (-0.065, 0.065)[spec["objects"].index(obj)]
