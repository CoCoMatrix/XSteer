"""Simulator checks for native endpoint acceptance and condition binding."""

import os

import pytest

from platforms.robotwin.adapter import RoboTwinAdapter
from platforms.robotwin.tasks import solve
from xsteer.suite_builder import collect_entries


@pytest.fixture
def solved_state(request):
    pytest.importorskip("sapien")
    if not os.environ.get("ROBOTWIN_ROOT"):
        pytest.skip("set ROBOTWIN_ROOT to the verified simulator checkout")
    entry = next(e for e in collect_entries("robotwin") if e.entry_id == request.param)
    adapter = RoboTwinAdapter()
    try:
        adapter.reset(entry, entry.seeds[0])
        assert not hasattr(adapter.env.robot.left_planner, "planning_world")
        assert not hasattr(adapter.env.robot.left_planner, "planner")
        solve(adapter, entry)
        assert adapter.check_success(entry)["success"], adapter.env.evidence.result()
        yield adapter, entry, adapter.get_state()
    finally:
        adapter.close()


@pytest.mark.parametrize("solved_state", ["RT-SPA-003", "RT-SPA-003-B"], indirect=True)
def test_car_placement_uses_native_xy_even_when_inverted(solved_state):
    import sapien

    adapter, entry, snapshot = solved_state
    car = adapter.env.objects["car"]
    pose = car.get_pose()
    car.actor.set_pose(sapien.Pose(pose.p, [0, 1, 0, 0]) * sapien.Pose(q=pose.q))
    assert adapter.check_success(entry)["success"]
    adapter.reset(entry, entry.seeds[0])
    adapter.set_state(snapshot)
    assert adapter.check_success(entry)["success"]


@pytest.mark.parametrize("solved_state", ["RT-SEM-004"], indirect=True)
def test_padlock_uses_mother_height_tolerance(solved_state):
    import sapien

    adapter, entry, snapshot = solved_state
    env = adapter.env
    subject = env.subject
    pose = subject.get_pose()
    target = env.pad.get_pose().p
    subject.actor.set_pose(sapien.Pose(target + [0, 0, 0.008], pose.q))
    assert adapter.check_success(entry)["success"]
    subject.actor.set_pose(sapien.Pose(target + [0, 0, 0.012], pose.q))
    assert not adapter.check_success(entry)["success"]
    adapter.set_state(snapshot)
    assert adapter.check_success(entry)["success"]


@pytest.mark.parametrize("solved_state", ["RT-SPA-001"], indirect=True)
def test_cup_selection_excludes_a_second_cup_on_the_coaster(solved_state):
    adapter, entry, snapshot = solved_state
    env = adapter.env
    selected, other = (env.objects[key] for key in env.ordered_keys())
    original = other.get_pose()
    other.actor.set_pose(selected.get_pose())
    assert not env.evidence.result("A")["success"]
    assert not env.evidence.result("B")["success"]
    other.actor.set_pose(original)
    assert adapter.check_success(entry)["success"]
    adapter.set_state(snapshot)
    assert adapter.check_success(entry)["success"]


@pytest.mark.parametrize("solved_state", ["RT-SEM-001"], indirect=True)
def test_handover_uses_native_endpoint_without_history(solved_state):
    adapter, entry, _ = solved_state
    goal_pose = adapter.env.subject.get_pose()
    adapter.reset(entry, entry.seeds[0])
    adapter.env.subject.actor.set_pose(goal_pose)
    assert adapter.check_success(entry)["success"]


@pytest.mark.parametrize("solved_state", ["RT-SEM-005"], indirect=True)
def test_mill_must_be_on_its_original_side(solved_state):
    import sapien

    adapter, entry, snapshot = solved_state
    env = adapter.env
    pose = env.subject.get_pose()
    position = pose.p.copy()
    position[0] = 2 * env.pot.get_pose().p[0] - position[0]
    env.subject.actor.set_pose(sapien.Pose(position, pose.q))
    assert not adapter.check_success(entry)["rubric"]["same_side"]
    adapter.set_state(snapshot)
    assert adapter.check_success(entry)["success"]


@pytest.mark.parametrize("solved_state", ["RT-SEM-002", "RT-SEM-006"], indirect=True)
def test_basket_snapshot_restores_native_payload_contacts(solved_state):
    adapter, entry, snapshot = solved_state
    adapter.reset(entry, entry.seeds[0])
    assert not adapter.check_success(entry)["success"]
    adapter.set_state(snapshot)
    assert adapter.check_success(entry)["success"]


@pytest.mark.parametrize("solved_state", ["RT-REB-004"], indirect=True)
def test_rebind_accepts_the_selected_binding(solved_state):
    import sapien

    adapter, entry, snapshot = solved_state
    env = adapter.env
    assert {
        condition for condition in env.conditions if env.evidence.result(condition)["success"]
    } == {entry.task_kwargs["condition"]}
    adapter.reset(entry, entry.seeds[0])
    adapter.set_state(snapshot)
    assert adapter.check_success(entry)["success"]

    env = adapter.env
    bottle = env.objects["A"]
    scale_point = env.objects["D"].get_functional_point(0, "pose").p
    bottle.actor.set_pose(sapien.Pose(scale_point, bottle.get_pose().q))
    assert env.evidence.result("CB")["rubric"]["selected_destination"]
    assert env.evidence.result("AD")["rubric"]["selected_destination"]
    assert not env.evidence.result("CB")["success"]
    assert not env.evidence.result("AD")["success"]


@pytest.mark.parametrize("entry_id", ["RT-REB-005", "RT-REB-006"])
def test_rebind_plate_and_dustbin_use_destination_rules(entry_id):
    sapien = pytest.importorskip("sapien")
    if not os.environ.get("ROBOTWIN_ROOT"):
        pytest.skip("set ROBOTWIN_ROOT to the verified simulator checkout")
    entry = next(e for e in collect_entries("robotwin") if e.entry_id == entry_id)
    adapter = RoboTwinAdapter()
    try:
        adapter.reset(entry, entry.seeds[0])
        objects = adapter.env.objects
        if entry_id == "RT-REB-005":
            bowl = objects["A"]
            bowl.actor.set_pose(sapien.Pose([-0.407, 0.018, 0.238], bowl.get_pose().q))
            assert adapter.check_success(entry)["success"]
            bowl.actor.set_pose(sapien.Pose([-0.407, 0.018, 0.19], bowl.get_pose().q))
            assert not adapter.check_success(entry)["success"]
        else:
            bottle = objects["C"]
            start = bottle.get_pose()
            bottle.actor.set_pose(sapien.Pose(start.p + [0, 0, 0.01], start.q))
            assert not adapter.check_success(entry)["success"]
            plate = objects["B"].get_pose().p
            bottle.actor.set_pose(sapien.Pose(plate, start.q))
            assert adapter.check_success(entry)["success"]
            adapter.env.robot.left_gripper_val = 0.0
            assert not adapter.check_success(entry)["success"]
    finally:
        adapter.close()


def test_stack_beside_resamples_the_known_solved_layout():
    pytest.importorskip("sapien")
    if not os.environ.get("ROBOTWIN_ROOT"):
        pytest.skip("set ROBOTWIN_ROOT to the verified simulator checkout")
    entries = {entry.entry_id: entry for entry in collect_entries("robotwin")}
    adapter = RoboTwinAdapter()
    try:
        scene_seeds = set()
        for entry_id in ("RT-SPA-004", "RT-SPA-004-B"):
            entry = entries[entry_id]
            adapter.reset(entry, 100021)
            assert not adapter.check_success(entry)["success"]
            scene_seeds.add(adapter.env.scene_seed)
        assert len(scene_seeds) == 1 and 100021 not in scene_seeds
    finally:
        adapter.close()
