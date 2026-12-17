"""Smoke tests for the registered GR1 Instruct environments."""

import numpy as np
import pytest

from platforms.robocasa_gr1.adapter import RoboCasaGR1Adapter
from platforms.robocasa_gr1.tasks import SOLVERS
from xsteer.suite_builder import collect_entries

robocasa = pytest.importorskip("robocasa")
if not hasattr(robocasa, "Tabletop"):
    pytest.skip("Requires isolated GR1 fork", allow_module_level=True)


def test_reset_returns_state_in_conventions():
    adapter = RoboCasaGR1Adapter()
    entry = next(e for e in collect_entries("robocasa_gr1") if e.split.value == "spatial")
    try:
        obs = adapter.reset(entry, entry.seeds[0])
        state = adapter.privileged_state()
        assert state.t == 0
        assert adapter.env.obj_instance_split == "A"
        assert set(state.ee_pose) == set(adapter.capabilities.arms)
        assert all(pose.shape == (7,) for pose in state.ee_pose.values())
        assert set(state.cameras) == set(adapter.capabilities.cameras)
        assert obs["instruction"] == entry.instruction
    finally:
        adapter.close()


def test_counterfactual_restore_round_trips_integration_state():
    adapter = RoboCasaGR1Adapter()
    group = "GR1_rebind_PnPBottleToCabinetClose_to_drawer"
    a, b = [entry for entry in collect_entries(adapter.name) if entry.counterfactual_group == group]
    seed = a.seeds[0]
    try:
        adapter.reset(a, seed)
        SOLVERS[a.task](adapter, a)
        saved = adapter.get_state()
        assert adapter.check_success(a)["success"]
        adapter.reset(b, seed)
        adapter.set_state(saved)
        np.testing.assert_array_equal(adapter.get_state()["physical"], saved["physical"])
        assert not adapter.check_success(b)["success"]
    finally:
        adapter.close()


@pytest.fixture
def reset_gr1():
    adapter = RoboCasaGR1Adapter()
    entries = {e.entry_id.removeprefix("robocasa-gr1-"): e for e in collect_entries(adapter.name)}

    def reset(name, seed):
        entry = entries[name]
        adapter.reset(entry, seed)
        return adapter, entry

    yield reset
    adapter.close()


def test_composition_objects_are_supported_and_clear_of_door_swing(reset_gr1):
    from platforms.robocasa_gr1.tasks.common import has_upward_contact, pose

    adapter, _ = reset_gr1("GR1_composition_wine_then_milk-A", 100001)
    env = adapter.env
    for name in ("wine", "milk"):
        assert has_upward_contact(env, env.objects[name], env.counter), name
        assert np.linalg.norm(pose(env, name)[:3] - env.object_placements[name][0]) < 0.05
    for fraction in np.linspace(0, 0.95, 20):
        for fixture in env.targets.values():
            fixture.set_door_state(min=fraction, max=fraction, env=env, rng=env.rng)
        env.sim.forward()
        for fixture in env.targets.values():
            assert not any(env.check_contact(fixture, obj) for obj in env.objects.values())


def test_carrot_reset_keeps_both_choices_on_the_placemat(reset_gr1):
    from platforms.robocasa_gr1.tasks.common import has_upward_contact, pose

    adapter, _ = reset_gr1("GR1_spatial_carrots_lr-A", 100003)
    env = adapter.env
    for name in ("obj", "obj_1"):
        assert has_upward_contact(env, env.objects[name], env.objects["source"]), name
    assert pose(env, "obj")[0] < pose(env, "obj_1")[0]


def test_plate_region_has_separated_reset_landmarks_and_exclusive_goals(reset_gr1):
    from platforms.robocasa_gr1.tasks.common import pose

    adapter, entry = reset_gr1("GR1_spatial_unnamed_plate_region-B", 100001)
    env = adapter.env
    camera_right = adapter.data.cam_xmat[adapter.camera_id].reshape(3, 3)[:2, 0].copy()
    camera_right /= np.linalg.norm(camera_right)
    markers = [env.sim.data.get_geom_xpos(f"xsteer_marker_{i}")[:2].copy() for i in range(2)]
    marker_x = sorted(marker @ camera_right for marker in markers)
    assert marker_x[1] - marker_x[0] >= 0.075
    SOLVERS[entry.task](adapter, entry)
    assert adapter.check_success(entry)["success"]
    assert pose(env, "obj")[:2] @ camera_right < marker_x[0]
    state = adapter.get_state()
    _, peer = reset_gr1("GR1_spatial_unnamed_plate_region-A", 100001)
    adapter.set_state(state)
    assert not adapter.check_success(peer)["success"]


@pytest.mark.parametrize("seed", [100000, 100001, 100002, 100003, 100004])
def test_shelf_source_is_visible_on_a_distinct_level(reset_gr1, seed):
    import mujoco

    adapter, _ = reset_gr1("PnPObjectsShelfLevelToLevel-A", seed)
    env = adapter.env
    shelf = env.objects["obj_container"]
    source = shelf.closest_spawn_id(env, env.objects["obj"])
    assert env._source_supports(source)
    assert source != env.target_site_id

    adapter.renderer.enable_segmentation_rendering()
    segmentation = adapter.renderer.render()[310:770, 110:1130]
    bodies = adapter.model.geom_bodyid
    object_geoms = np.flatnonzero(bodies == env.obj_body_id["obj"])
    mask = np.isin(segmentation[:, :, 0], object_geoms)
    assert np.any(mask & (segmentation[:, :, 1] == mujoco.mjtObj.mjOBJ_GEOM))


@pytest.mark.parametrize("task", ["GR1_spatial_apples_lr-A", "GR1_semantic_apricot-A"])
def test_selection_resets_with_cotrain_posture(reset_gr1, task):
    adapter, _ = reset_gr1(task, 100000)
    state = adapter.privileged_state()
    camera = np.asarray(state.cameras[adapter.capabilities.cameras[0]].T_world_cam)
    tcp = state.ee_pose["right"][:3]
    depth = camera[:3, 2] @ (tcp - camera[:3, 3])
    assert 0.33 < depth < 0.47, depth


def test_selection_stays_at_rest_after_noops(reset_gr1):
    import mujoco

    adapter, _ = reset_gr1("GR1_semantic_beet-B", 100003)
    for _ in range(10):
        adapter._advance(adapter.noop_action())
    velocity = np.empty(6)
    mujoco.mj_objectVelocity(
        adapter.model,
        adapter.data,
        mujoco.mjtObj.mjOBJ_BODY,
        adapter.env.obj_body_id["obj"],
        velocity,
        0,
    )
    assert np.linalg.norm(velocity[3:]) <= 0.02
    assert np.linalg.norm(velocity[:3]) <= 0.2
