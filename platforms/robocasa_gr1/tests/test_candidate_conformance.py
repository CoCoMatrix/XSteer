"""Physics regressions for the GR1 runtime."""

import numpy as np
import pytest

from platforms.robocasa_gr1.adapter import RoboCasaGR1Adapter
from platforms.robocasa_gr1.tasks import solve
from xsteer.suite_builder import collect_entries

robocasa = pytest.importorskip("robocasa")
if not hasattr(robocasa, "Tabletop"):
    pytest.skip("Requires isolated GR1 fork", allow_module_level=True)

ENTRIES = {e.entry_id.removeprefix("robocasa-gr1-"): e for e in collect_entries("robocasa_gr1")}

DRAWER_CASES = [
    ("GR1_rebind_PnPBottleToCabinetClose_to_drawer-A", 0),
    ("GR1_rebind_PnPBottleToCabinetClose_to_drawer-A", 1),
    ("GR1_rebind_PnPCupToDrawerClose_to_cabinet-B", 0),
    ("GR1_composition_cup_then_can-A", 0),
    ("GR1_composition_cup_then_can-A", 100001),
    ("GR1_composition_cup_then_can-A", 100002),
    ("GR1_composition_cup_then_bottle-A", 0),
    ("GR1_motion_cup_raised-A", 0),
]


@pytest.fixture
def adapter():
    instance = RoboCasaGR1Adapter()
    yield instance
    instance.close()


def advance(adapter, steps):
    for _ in range(steps):
        adapter._advance(adapter.noop_action())


@pytest.mark.parametrize(("case", "seed"), DRAWER_CASES)
def test_drawer_solve_stays_solved_and_round_trips(adapter, case, seed):
    entry = ENTRIES[case]
    adapter.reset(entry, seed)
    if entry.split.value == "composition":
        assert adapter.env.active_events() == []
        advance(adapter, 10)
        assert not adapter.env.monitor.failed
    solve(adapter, entry)
    assert adapter.check_success(entry)["success"]
    solved = adapter.get_state()
    advance(adapter, 20)
    assert adapter.check_success(entry)["success"]
    adapter.reset(entry, seed)
    adapter.set_state(solved)
    assert adapter.check_success(entry)["success"]
    advance(adapter, 1)
    assert adapter.check_success(entry)["success"]


def test_open_drawer_cached_box_cannot_accept_outside_cup(adapter):
    from platforms.robocasa_gr1.tasks.common import fixture_inside, move, pose
    from platforms.robocasa_gr1.tasks.diagnostics import close_fixture, into_fixture

    entry = ENTRIES["GR1_rebind_PnPCupToDrawerClose_to_cabinet-B"]
    adapter.reset(entry, 0)
    env = adapter.env
    fixture = env.targets["drawer"]
    into_fixture(env, "cup", fixture)
    opened_pose = pose(env, "cup")
    assert fixture_inside(env, "cup", "drawer")
    close_fixture(env, fixture)
    move(env, "cup", opened_pose[:3], opened_pose[3:])
    assert not fixture_inside(env, "cup", "drawer")
    snapshot = adapter.get_state()
    adapter.reset(entry, 0)
    adapter.set_state(snapshot)
    assert not fixture_inside(adapter.env, "cup", "drawer")
    assert not adapter.check_success(entry)["success"]


@pytest.mark.parametrize("seed", range(5))
def test_plate_regions_settle_and_distinguish_across_envs(adapter, seed):
    a, b = [ENTRIES[f"GR1_spatial_unnamed_plate_region-{side}"] for side in ("A", "B")]
    for entry, peer in ((a, b), (b, a)):
        obs = adapter.reset(entry, seed)
        assert np.array_equal(obs["egoview_image"], adapter.frame())
        assert obs["egoview_image"].shape == (256, 256, 3)
        solve(adapter, entry)
        advance(adapter, 40)
        assert adapter.check_success(entry)["success"]
        other = RoboCasaGR1Adapter()
        try:
            other.reset(peer, seed)
            assert other.env is not adapter.env
            other.set_state(adapter.get_state())
            assert not other.env._check_success()
            assert not other.check_success(peer)["success"]
        finally:
            other.close()


def test_native_placement_scores_immediately_and_after_restore(adapter):
    from platforms.robocasa_gr1.tasks.common import move, pose
    from platforms.robocasa_gr1.tasks.diagnostics import into_container, park_arms

    entry = ENTRIES["GR1_spatial_apples_lr-A"]
    adapter.reset(entry, 0)
    env = adapter.env
    original = pose(env, env.selected)
    park_arms(env)
    into_container(env, env.selected, env.goal)
    assert adapter.check_success(entry)["success"]

    snapshot = adapter.get_state()
    adapter.reset(entry, 0)
    adapter.set_state(snapshot)
    env = adapter.env
    assert adapter.check_success(entry)["success"]

    move(env, env.selected, original[:3], original[3:])
    assert not adapter.check_success(entry)["success"]


@pytest.mark.parametrize("side", ("A", "B"))
def test_semantic_requires_only_the_named_category_at_success(adapter, side):
    from platforms.robocasa_gr1.tasks.common import move, pose
    from platforms.robocasa_gr1.tasks.diagnostics import into_container, park_arms

    entry = ENTRIES[f"GR1_semantic_apricot-{side}"]
    adapter.reset(entry, entry.seeds[0])
    env = adapter.env
    park_arms(env)
    other = "obj_1" if side == "A" else "obj"
    original = pose(env, other)
    into_container(env, env.selected, env.goal, offset=-0.025)
    assert adapter.check_success(entry)["success"]

    into_container(env, other, env.goal, offset=0.025)
    assert env._native_placement(env.selected, env.goal)
    assert env._native_placement(other, env.goal)
    assert not adapter.check_success(entry)["success"]

    move(env, other, original[:3], original[3:])
    assert adapter.check_success(entry)["success"]


def test_spatial_scoring_ignores_contact_history(adapter):
    from platforms.robocasa_gr1.tasks.common import move, pose
    from platforms.robocasa_gr1.tasks.diagnostics import into_container, park_arms

    entry = ENTRIES["GR1_spatial_apples_lr-A"]
    adapter.reset(entry, 0)
    env = adapter.env
    park_arms(env)
    into_container(env, env.selected, env.goal)
    advance(adapter, 20)
    assert adapter.check_success(entry)["success"]

    other = "obj_1"
    original = pose(env, other)
    fingers = env.robots[0].gripper["right"].important_geoms["right_fingerpad"]
    move(env, other, env.sim.data.get_geom_xpos(fingers[0]), original[3:])
    assert env.check_contact(fingers, env.objects[other])
    advance(adapter, 1)
    move(env, other, original[:3], original[3:])
    assert adapter.check_success(entry)["success"]


def test_noop_holds_last_finger_command_across_restore(adapter):
    entry = ENTRIES["GR1_spatial_apples_lr-A"]
    adapter.reset(entry, 0)
    env = adapter.env
    joints = [
        env.sim.model.joint_name2id(joint)
        for gripper in env.robots[0].gripper.values()
        for joint in gripper.joints
    ]
    positions = env.sim.model.jnt_qposadr[joints]
    start = env.sim.data.qpos[positions].copy()
    advance(adapter, 40)
    drift = np.max(np.abs(env.sim.data.qpos[positions] - start))
    print(f"max finger drift over 40 resting steps: {drift:.6f} rad")
    assert drift < 0.02
    lo, hi = env.robots[0].composite_controller._action_split_indexes["right_gripper"]
    action = adapter.noop_action()
    action[lo:hi] = [0.08, 0.07, 0.06, 0.05, 0.04, 0.03]
    adapter._advance(action)
    snapshot = adapter.get_state()
    adapter.reset(entry, 0)
    adapter.set_state(snapshot)
    assert np.array_equal(adapter.noop_action()[lo:hi], action[lo:hi])


@pytest.mark.parametrize(
    "case",
    [
        "PnPObjectsShelfToCounter-A",
        "PnPObjectsTieredBasketToCounter-A",
        "PnPObjectsShelfLevelToLevel-A",
        "PnPObjectsTieredBasketLevelToLevel-A",
    ],
)
def test_novel_source_stays_supported_with_native_instruction(adapter, case):
    entry = ENTRIES[case]
    obs = adapter.reset(entry, 100001)
    env = adapter.env
    assert obs["instruction"] == env.get_ep_meta()["lang"]
    source = env.objects["obj_container"]
    level = source.closest_spawn_id(env, env.objects["obj"])
    assert level >= 0
    target = getattr(env, "target_site_id", None)
    if target is not None:
        assert target != level
        assert f"#{target + 1}" in obs["instruction"]

    advance(adapter, 10)
    assert source.closest_spawn_id(env, env.objects["obj"]) == level
    assert not adapter.check_success(entry)["success"]


def test_shelf_level_scores_a_settled_supported_object(adapter):
    entry = ENTRIES["PnPObjectsShelfLevelToLevel-A"]
    adapter.reset(entry, 2)
    advance(adapter, 10)
    solve(adapter, entry)
    assert adapter.check_success(entry)["success"]
    advance(adapter, 20)
    assert adapter.check_success(entry)["success"]


@pytest.mark.parametrize(
    "case", ["GR1_composition_cup_then_bottle-A", "PnPObjectsShelfLevelToLevel-A"]
)
def test_noop_and_diagnostic_hold_egoview(adapter, case):
    entry = ENTRIES[case]
    adapter.reset(entry, 100000)
    initial = adapter.get_state()
    indices = [
        adapter.model.jnt_qposadr[i]
        for i in range(adapter.model.njnt)
        if adapter.model.joint(i).name.startswith(("robot0_", "gripper0_"))
    ]
    start = adapter.data.qpos[indices].copy()
    camera_pos = adapter.data.cam_xpos[adapter.camera_id].copy()
    camera_rot = adapter.data.cam_xmat[adapter.camera_id].copy()

    def assert_camera_held():
        assert np.linalg.norm(adapter.data.cam_xpos[adapter.camera_id] - camera_pos) < 0.001
        assert np.linalg.norm(adapter.data.cam_xmat[adapter.camera_id] - camera_rot) < 0.002

    for _ in range(40):
        advance(adapter, 1)
        assert np.max(np.abs(adapter.data.qpos[indices] - start)) < 0.03
        assert_camera_held()

    adapter.set_state(initial)
    solve(adapter, entry)
    assert adapter.check_success(entry)["success"]
    assert_camera_held()
