"""Protocol regression tests. Physics integration is exercised by the review runner."""

import pytest

pytest.importorskip("robocasa")
from robosuite.environments.base import REGISTERED_ENVS

from platforms.robocasa365.proposal_catalog import COMPOSITION, PROPOSALS
from platforms.robocasa365.tasks import SOLVERS
from platforms.robocasa365.tasks.sequence import OrderedEvents
from xsteer.suite_builder import build_suite


def test_registry_and_catalog():
    suite = build_suite("robocasa365", "dev")
    assert {e.base_task for e in suite.entries if e.split.value == "novel"} == {
        name for name, row in PROPOSALS.items() if row["split"] == "Novel"
    }
    assert len(suite.entries) == 52
    assert all(e.task in REGISTERED_ENVS and e.task in SOLVERS for e in suite.entries)
    assert all(
        e.base_task in REGISTERED_ENVS for e in suite.entries if e.split.value == "composition"
    )
    assert all(
        e.counterfactual_group is None
        for e in suite.entries
        if e.split.value in ("motion", "novel")
    )


@pytest.mark.parametrize("orders", list(COMPOSITION.values()))
def test_temporal_order_and_cross_variant_restore(orders):
    from platforms.robocasa365.adapter import RoboCasa365Adapter

    adapter = RoboCasa365Adapter()
    for order in orders:
        monitor = OrderedEvents(order)
        for e in order:
            monitor.observe({e})
        assert monitor.complete
        # A solved physical terminal state cannot fabricate the preceding events.
        terminal_only = OrderedEvents(order)
        terminal_only.observe({order[-1]})
        assert not terminal_only.complete
        terminal_only.observe({order[1]})
        assert terminal_only.failed
        # A's actual history is incompatible with B, even when their end states agree.
        other = OrderedEvents(orders[1] if order == orders[0] else orders[0])
        other.restore(monitor.snapshot())
        assert other.failed and not other.complete
        solved = {"physical": [1, 2], "task_history": {"monitor": monitor.snapshot()}}
        restored = {"physical": [1, 2], "task_history": {"monitor": other.snapshot()}}
        assert adapter.state_for_comparison(solved) == adapter.state_for_comparison(restored)
        assert not solved["task_history"]["monitor"]["failed"]
        assert restored["task_history"]["monitor"]["failed"]
        restored["task_history"]["monitor"]["events"] = []
        assert adapter.state_for_comparison(solved) != adapter.state_for_comparison(restored)


def test_repeated_observation_and_simultaneous_events():
    m = OrderedEvents(["a", "b"])
    for _ in range(20):
        m.observe({"a"})
    assert m.events == ["a"] and not m.complete
    m.observe({"a", "b"})
    assert m.complete
    m = OrderedEvents(["a", "b"])
    m.observe({"a", "b"})
    assert m.failed


def test_initially_closed_is_baseline_not_close_event():
    m = OrderedEvents(["open", "close"])
    m.baseline = {"close"}
    m.observe({"close"})
    assert m.events == [] and not m.failed
    m.observe({"open"})
    m.observe({"close"})
    assert m.complete


def test_prefix_history_restore_keeps_order():
    monitor = OrderedEvents(["a", "b", "c"])
    monitor.observe({"a"})
    restored = OrderedEvents(["a", "b", "c"])
    restored.restore(monitor.snapshot())
    restored.observe({"b"})
    restored.observe({"c"})
    assert restored.complete and monitor.events == ["a"]


def test_collision_is_latched_and_history_restores():
    from platforms.robocasa365.tasks.placement_tasks import REGISTERED

    name = "PickPlaceCounterToCabinet_motion_cabinet_detour"
    env = object.__new__(REGISTERED[name])
    env._handle_grasp = False
    env._barrier_hit = True
    snapshot = env.get_task_history()
    env._barrier_hit = False
    env.set_task_history(snapshot)
    assert env._barrier_hit
    env.reset_task_history()
    assert not env._barrier_hit


def test_raw_terminal_restore_cannot_reuse_sequence_evidence():
    from types import SimpleNamespace

    from platforms.robocasa365.adapter import RoboCasa365Adapter
    from platforms.robocasa365.tasks.composition_tasks import REGISTERED

    name = "robocasa_composition_drawer_cabinet_close"
    env = object.__new__(REGISTERED[name])
    env.order = env.orders[0]
    env.monitor = OrderedEvents(env.order)
    for event in env.order:
        env.monitor.observe({event})
    assert env.monitor.complete
    env.active_events = lambda: {"cab_open", "drawer_closed"}
    env.sim = SimpleNamespace(set_state_from_flattened=lambda state: None, forward=lambda: None)
    adapter = RoboCasa365Adapter()
    adapter.env = env
    adapter.set_state([0])
    assert not env.monitor.complete
    env.monitor.observe(env.active_events())
    assert env.monitor.events == []


def test_repeated_native_placement_does_not_change_order():
    monitor = OrderedEvents(["placed", "cab_open"])
    monitor.observe({"placed"})
    monitor.observe(set())
    monitor.observe({"placed"})
    assert monitor.events == ["placed"]
    monitor.observe({"placed", "cab_open"})
    assert monitor.complete


def test_stove_rebind_uses_native_pan_contact_and_distance(monkeypatch):
    from platforms.robocasa365.tasks import placement_tasks

    env = object.__new__(placement_tasks.REGISTERED["robocasa_rebind_pan_stove_to_sink"])
    env._ready = True
    env.target_name = "obj"
    env._goal = "stove"
    inside = {"container"}

    def in_receptacle(_, name, container, *, th):
        assert (name, th) == ("obj", 0.07)
        return container in inside

    monkeypatch.setattr(placement_tasks.OU, "check_obj_in_receptacle", in_receptacle)
    monkeypatch.setattr(placement_tasks.OU, "gripper_obj_far", lambda *_: True)
    assert env._check_success()
    env._goal = "sink"
    assert not env._check_success()
    inside.add("sink_pan")
    assert not env._check_success()
    inside.remove("container")
    assert env._check_success()


@pytest.mark.parametrize(
    "name",
    [
        "PickPlaceDrawerToCounter_motion_drawer_over_rail",
        "PickPlaceCounterToCabinet_motion_sideways_mug",
    ],
)
def test_motion_requires_only_native_success_and_its_factor(name):
    from platforms.robocasa365.tasks import placement_tasks

    env = object.__new__(placement_tasks.REGISTERED[name])
    env._ready = True
    env._goal = env.spec["goal"]
    env.target_name = "obj"
    env.reset_task_history()
    env._in_goal = lambda *_: True
    if env.spec["change"] == "sideways":
        assert not env._check_success()
        env._handle_grasp = True
        assert env._check_success()
    else:
        assert env._check_success()
        env._barrier_hit = True
        assert not env._check_success()
    env._in_goal = lambda *_: False
    assert not env._check_success()


def test_wash_fruit_colander_sorts_the_native_regions(monkeypatch):
    from types import SimpleNamespace

    from platforms.robocasa365.tasks.novel import (
        DeterministicWashFruitColander,
        wash_fruit_colander,
    )

    left = {"offset": [-1, 0, 0], "size": [0.3, 0.3]}
    right = {"offset": [1, 0, 0], "size": [0.3, 0.3]}
    layouts = iter([{"geom_0": right, "geom_1": left}, {"geom_0": left, "geom_1": right}])

    def setup(env):
        env.counter = SimpleNamespace(get_reset_regions=lambda *_args, **_kwargs: next(layouts))

    monkeypatch.setattr(wash_fruit_colander.WashFruitColander, "_setup_kitchen_references", setup)
    env = object.__new__(DeterministicWashFruitColander)
    env._setup_kitchen_references()

    for _ in range(2):
        assert list(env.counter.get_reset_regions(env, loc="left_right").values()) == [left, right]


def test_region_uses_reset_landmarks(monkeypatch):
    from types import SimpleNamespace

    import numpy as np

    from platforms.robocasa365.tasks import placement_tasks as pt

    env = object.__new__(pt.REGISTERED["PickPlaceSinkToCounter_spatial_unnamed_counter_region"])
    env._goal = "region"
    env.choice = "between"
    env.sim = SimpleNamespace()
    positions = {
        "item0": np.array([1.0, 0.0, 0.0]),
        "plate": np.array([0.0, 0.0, 0.0]),
        "bowl": np.array([2.0, 0.0, 0.0]),
    }
    monkeypatch.setattr(pt, "pose", lambda _, name: positions[name].copy())
    monkeypatch.setattr(pt, "footprint", lambda *_: positions["plate"][None, :2])
    monkeypatch.setattr(pt, "get_camera_extrinsic_matrix", lambda *_: np.eye(4))
    env._after_settle()
    assert env._region_matches()
    positions["bowl"] += [0.0, 3.0, 0.0]
    positions["plate"] += [0.0, 3.0, 0.0]
    assert env._region_matches()
    positions["item0"] += [0.0, 3.0, 0.0]
    assert not env._region_matches()


@pytest.mark.parametrize(
    ("task", "predicate"),
    [
        ("PickPlaceCounterToCabinet_spatial_three_bowls_middle", "obj_inside_of"),
        ("PickPlaceSinkToCounter_spatial_two_apples_front_back", "check_obj_in_receptacle"),
        ("PickPlaceDrawerToCounter_spatial_two_spoons_left_right", "check_obj_any_counter_contact"),
    ],
)
def test_spatial_distractor_placement_ignores_gripper_distance(monkeypatch, task, predicate):
    from platforms.robocasa365.tasks import placement_tasks as pt

    env = object.__new__(pt.REGISTERED[task])
    env._ready = True
    env.target_name = "item0"
    env._goal = env.spec["goal"]
    env.cab = "cabinet"
    env.counter = "counter"
    env.objects = {"item0": object(), "item1": object(), "container": object()}
    env.check_contact = lambda obj, fixture: (
        obj is env.objects["container"] and fixture == "counter"
    )
    placed = {"item0", "item1"}
    far = {"item0"}
    monkeypatch.setattr(pt.OU, predicate, lambda _, name, *_args: name in placed)
    monkeypatch.setattr(pt.OU, "gripper_obj_far", lambda _, name: name in far)

    assert not env._check_success()
    placed.remove("item1")
    assert env._check_success()
    far.clear()
    assert not env._check_success()
