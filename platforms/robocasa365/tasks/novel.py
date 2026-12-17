"""Deterministic reset and predicate diagnostics for the official Novel tasks."""

import numpy as np
from robocasa.environments.kitchen.composite.washing_fruits_and_vegetables import (
    wash_fruit_colander,
)
from robosuite.utils.transform_utils import axisangle2quat, convert_quat, quat2mat, quat_multiply

from .common import SettledReset, local_to_world, place, pose


class DeterministicWashFruitColander(SettledReset, wash_fruit_colander.WashFruitColander):
    """Mother task: WashFruitColander.
    Change: enumerate counter reset regions in geometric order and settle the fruit.
    Success: all sampled fruit are in the colander under running water.
    """

    def _setup_kitchen_references(self):
        super()._setup_kitchen_references()
        upstream_regions = self.counter.get_reset_regions

        def ordered_regions(*args, **kwargs):
            regions = upstream_regions(*args, **kwargs)
            # RoboCasa 425684d deduplicates XML elements with set(), which orders them
            # by identity. The sampler consumes dict.values() in insertion order.
            return dict(
                sorted(
                    regions.items(),
                    key=lambda item: (tuple(item[1]["offset"]), tuple(item[1]["size"])),
                )
            )

        self.counter.get_reset_regions = ordered_regions


def _fill(env, receptacle, names):
    center = pose(env, receptacle)[:3]
    container = env.objects[receptacle]
    center[2] += container.top_offset[2]
    radius = 0.34 * container.horizontal_radius
    for i, name in enumerate(names):
        angle = 2 * np.pi * i / len(names)
        offset = [radius * np.cos(angle), radius * np.sin(angle), 0] if len(names) > 1 else 0
        place(env, name, center + offset)


def _settled_success(adapter, steps):
    for _ in range(steps):
        adapter.step(adapter.noop_action())
        if adapter.env._check_success():
            return True
    return False


def _place_on_clear_board(adapter, tool, board, food):
    env = adapter.env
    board_pose = pose(env, board)
    board_quat = convert_quat(board_pose[3:], to="xyzw")
    rotation = quat2mat(board_quat)
    board_object = env.objects[board]
    center = board_pose[:3] + rotation @ board_object.top_offset
    board_size = np.ptp(board_object.get_bbox_points(), axis=0)[:2]
    tool_size = np.ptp(env.objects[tool].get_bbox_points(), axis=0)[:2]
    candidates = []
    for yaw, footprint in ((0, tool_size), (np.pi / 2, tool_size[::-1])):
        if np.any(footprint > board_size):
            continue
        local_quat = axisangle2quat(np.array([0, 0, yaw]))
        quat = convert_quat(quat_multiply(board_quat, local_quat), to="wxyz")
        clearance = (board_size - footprint) * 0.45
        candidates.extend(
            (center + rotation[:, :2] @ ([x, y] * clearance), quat)
            for x in (-1, 0, 1)
            for y in (-1, 0, 1)
        )
    food_position = pose(env, food)[:2]
    candidates.sort(key=lambda candidate: -np.linalg.norm(candidate[0][:2] - food_position))
    state = env.sim.get_state().flatten()
    for point, quat in candidates:
        env.sim.set_state_from_flattened(state)
        place(env, tool, point, quat=quat)
        if any(
            env.check_contact(env.objects[tool], obj)
            for name, obj in env.objects.items()
            if name not in {tool, board}
        ):
            continue
        for _ in range(35):
            adapter.step(adapter.noop_action())
        if env._check_success():
            return


def _wash(adapter):
    env = adapter.env
    env.sink.set_handle_state(mode="on", env=env, rng=env.rng)
    env.sim.forward()
    water = env.sim.data.get_site_xpos(env.sink.water_site.get("name")).copy()
    state = env.sim.get_state().flatten()
    radius = env.objects["colander"].horizontal_radius
    fruits = [f"fruit{i}" for i in range(env.num_fruit)]
    # The faucet can be over the divider of a double basin. Try the basin side
    # within reach of the stream so the colander rests level before filling.
    for region in env.sink.get_reset_regions(env).values():
        basin = local_to_world(env.sink, region["offset"])
        offset = basin[:2] - water[:2]
        distance = np.linalg.norm(offset)
        if distance > radius:
            offset *= radius / distance
        for fraction in (0, 0.85, 0.55):
            env.sim.set_state_from_flattened(state)
            env.sim.forward()
            point = basin.copy()
            point[:2] = water[:2] + fraction * offset
            place(env, "colander", point)
            for _ in range(12):
                adapter.step(adapter.noop_action())
            _fill(env, "colander", fruits)
            if _settled_success(adapter, 35):
                return


def solve(adapter, entry):
    """Place objects in physical contact and let the official predicate judge the result."""
    env = adapter.env
    if entry.base_task == "ArrangeTea":
        _fill(env, "container", ["obj", "obj2"])
        env.cab.close_door(env)
    elif entry.base_task == "BreadSelection":
        _fill(env, "cutting_board", ["croissant", "jam"])
    elif entry.base_task == "CuttingToolSelection":
        _place_on_clear_board(adapter, env._CUTTING_MAP[env.food], "food_container", "food")
        return
    elif entry.base_task == "PortionHotDogs":
        _fill(env, "plate1", ["hotdog_bun1", "sausage1"])
        _fill(env, "plate2", ["hotdog_bun2", "sausage2"])
    elif entry.base_task == "WashFruitColander":
        _wash(adapter)
        return
    _settled_success(adapter, 35)


SOLVERS = dict.fromkeys(
    [
        "ArrangeTea",
        "BreadSelection",
        "CuttingToolSelection",
        "PortionHotDogs",
        "DeterministicWashFruitColander",
    ],
    solve,
)
