"""RoboCasa GR1 PolicyIO for end-to-end control and the harness hooks for hands (offline)."""

from types import SimpleNamespace

import numpy as np
import pytest
from test_e2e_harness import ENTRY, Arm, ArmIO

from platforms.robocasa_gr1 import policy_io as G
from platforms.robocasa_gr1.policy_io import RoboCasaGR1PolicyIO
from xsteer.agents import e2e_harness as E
from xsteer.interface.policy_eval import build_observation, validate_action
from xsteer.schema.suite import PlanStep, Split, SuiteEntry, Track

SPLIT = {"right": (0, 7), "left": (7, 14), "torso": (14, 17)}
SPLIT |= {"right_gripper": (17, 23), "left_gripper": (23, 29)}  # measured order in sim


def fake_adapter(entry=None):
    composite = SimpleNamespace(_action_split_indexes=SPLIT)
    return SimpleNamespace(
        name="robocasa_gr1",
        env=SimpleNamespace(robots=[SimpleNamespace(composite_controller=composite)]),
        noop_action=lambda: np.full(29, 9.0),
        entry=entry,
    )


def native_obs(hand_bend=0.0):
    obs = {"egoview_image": np.zeros((4, 4, 3), np.uint8), "robot0_joint_pos": np.arange(17.0)}
    for arm in ("left", "right"):
        obs[f"robot0_{arm}_gripper_qpos"] = np.full(11, hand_bend)
        obs[f"robot0_base_to_{arm}_eef_pos"] = np.array([0.3, 0.2, 0.1])
        obs[f"robot0_base_to_{arm}_eef_quat"] = np.r_[1.0, 0, 0, 0]
    return obs


def entry(split, steps):
    return SuiteEntry(
        entry_id=f"gr1-{split}",
        platform="robocasa_gr1",
        track=Track.INSTRUCT,
        split=split,
        base_task="PnPCupToDrawerClose",
        task="x",
        seeds=[0],
        instruction="x",
        factor="order",
        reference_plan=[PlanStep(subtask=f"s{i}", predicate="p") for i in range(steps)],
    )


def test_joint_mode_is_unchanged():
    io = RoboCasaGR1PolicyIO(fake_adapter())
    assert io.embodiment.action_types == ["joint", "ee"]
    raw = {
        "left_joint_pos": [1.0] * 7,
        "right_joint_pos": [2.0] * 7,
        "left_gripper": [5.0] * 6,
        "right_gripper": [-0.5] * 6,
    }
    _, action = validate_action(raw, io.embodiment)
    native = io.action_from_standard(action)
    np.testing.assert_array_equal(native[14:17], [9, 9, 9])  # waist holds
    np.testing.assert_array_equal(native[7:14], [1] * 7)
    np.testing.assert_array_equal(native[23:29], [3] * 6)  # clipped to the demos' [-3, 3]
    obs = build_observation(io, native_obs(), step=0, instruction="x")
    np.testing.assert_array_equal(obs["state"]["left_ee_pose"][:3], [0.3, 0.2, 0.1])


def test_ee_mode_reports_the_grasp_point_and_one_opening():
    io = RoboCasaGR1PolicyIO(fake_adapter())
    io.use_action_type("ee")
    assert io.embodiment.action_types == ["ee"]
    assert all(arm.ee_dof == 1 for arm in io.embodiment.arms)
    state = build_observation(io, native_obs(hand_bend=0.25), step=0, instruction="x")["state"]
    # identity eef orientation: the grasp point is the eef-frame offset added to the site
    for arm in ("left", "right"):
        np.testing.assert_allclose(
            state[f"{arm}_ee_pose"][:3], [0.3, 0.2, 0.1] + G.GRASP_OFFSET_EEF[arm]
        )
        assert state[f"{arm}_gripper"] == pytest.approx([0.75])
    # 9 cm towards the fingertips (-z), 6-7 cm out of the palm (-x), as measured in sim
    np.testing.assert_allclose(G.GRASP_OFFSET_EEF["left"], [-0.0637, -0.0155, -0.0892], atol=1e-3)
    np.testing.assert_allclose(G.GRASP_OFFSET_EEF["right"], [-0.0744, 0.0109, -0.0907], atol=1e-3)
    approach, closing = (np.array(v) for v in RoboCasaGR1PolicyIO.gripper_axes)
    for offset in G.GRASP_OFFSET_EEF.values():
        assert offset @ approach == pytest.approx(0.09, abs=0.002)
        assert offset @ closing == pytest.approx(0.069, abs=0.006)


def test_hand_opening_drives_the_flexions_with_the_thumb_opposed():
    np.testing.assert_allclose(G.hand_command(1.0), [0, 0, 0, 0, 0, 1])
    np.testing.assert_allclose(G.hand_command(0.0), np.ones(6))
    np.testing.assert_allclose(G.hand_command(0.4), [0.6] * 5 + [1])
    assert G.hand_opening(np.r_[1.0, np.zeros(10)]) == 1.0  # thumb rotation is not read
    assert G.hand_opening(np.full(11, 1.2)) == 0.0
    for opening in (0.0, 0.3, 1.0):  # fingers that follow the command read back the opening
        qpos = np.r_[1.0, np.full(10, G.hand_command(opening)[0])]
        assert G.hand_opening(qpos) == pytest.approx(opening)


def test_rotation_helpers_round_trip():
    rng = np.random.default_rng(0)
    for _ in range(20):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        q = q if q[0] >= 0 else -q
        np.testing.assert_allclose(G._mat_to_quat_wxyz(G._quat_wxyz_to_mat(q)), q, atol=1e-9)
        vector = rng.normal(size=3)
        vector *= rng.uniform(0, np.pi - 1e-3) / np.linalg.norm(vector)
        np.testing.assert_allclose(
            G._rotation_vector(G._rotation_matrix(vector)), vector, atol=1e-7
        )


def test_native_step_limit():
    assert RoboCasaGR1PolicyIO(fake_adapter()).native_step_limit() is None
    assert RoboCasaGR1PolicyIO(fake_adapter(entry(Split.MOTION, 1))).native_step_limit() == 720
    composition = RoboCasaGR1PolicyIO(fake_adapter(entry(Split.COMPOSITION, 3)))
    assert composition.native_step_limit() == 1080
    four = RoboCasaGR1PolicyIO(fake_adapter(entry(Split.COMPOSITION, 4)))
    assert four.native_step_limit() == 1440


# ---------------------------------------------------------------- harness hand hooks


class HandIO(ArmIO):
    gripper_axes = ((0.0, -1.0, 0.0), (0.0, 0.0, 1.0))
    gripper_symmetric = False
    e2e_hand = {"description": "A five-fingered hand.", "closing": "out of the palm"}


def hand_session(tmp_path, io_class):
    adapter = Arm()
    robot = E.RobotSession(
        adapter, ENTRY, 0, tmp_path / "ws", E.E2EConfig(max_steps=400), io=io_class(adapter)
    )
    return robot, robot.start()


def test_readme_describes_the_hand(tmp_path):
    robot, _ = hand_session(tmp_path, HandIO)
    readme = robot.readme()
    assert "A five-fingered hand." in readme
    assert "ee_closing = out of the palm" in readme
    assert "two fingers" not in readme and "palm then faces the other way" in readme
    gripper, _ = hand_session(tmp_path / "g", ArmIO)
    assert "two fingers" in gripper.readme()


def test_a_hand_is_not_turned_half_around(tmp_path):
    # Asking for the reversed closing direction is a half turn for a hand, not "no turn".
    for io_class, expected in ((ArmIO, None), (HandIO, -1)):
        robot, start = hand_session(tmp_path / io_class.__name__, io_class)
        closing = np.array(start["state"]["ee_closing"])
        approach = start["state"]["ee_approach"]
        target = ",".join(f"{v:g}" for v in -closing)
        reply = robot.handle(f"move_eef approach={','.join(map(str, approach))} closing={target}")
        assert reply["ok"]
        now = np.array(reply["state"]["ee_closing"])
        if expected is None:  # a parallel gripper keeps its orientation
            np.testing.assert_allclose(now, closing, atol=1e-3)
        else:
            np.testing.assert_allclose(now, -closing, atol=1e-3)


def test_gr1_wording_states_every_success_requirement():
    """Every dev entry's direct-control sentence names the hidden conditions its check tests."""
    from platforms.robocasa_gr1.wording import episode_instruction
    from xsteer.evaluate import load_suite

    entries = load_suite("robocasa_gr1", "dev").entries
    assert len(entries) == 60
    for entry in entries:
        text = episode_instruction(entry)
        split = entry.split.value
        assert text.endswith("."), entry.entry_id
        if split in ("semantic", "spatial", "novel"):
            assert "at least 25 cm away" in text and "both hands" in text, entry.entry_id
        if split in ("rebind", "motion", "composition"):
            assert text.endswith("completely shut."), entry.entry_id
            assert text.startswith(entry.instruction.strip().rstrip(".")), entry.entry_id
        if split == "composition":
            assert "order is checked" in text, entry.entry_id
    by_task = {e.entry_id.split("-", 2)[-1]: episode_instruction(e) for e in entries}
    assert "highest of its three levels" in by_task["PnPObjectsTieredBasketLevelToLevel-A"]
    assert "upper level" in by_task["PnPObjectsShelfLevelToLevel-A"]
    assert "rail" in by_task["GR1_motion_can_over_rail-A"]
    assert "right hand" in by_task["GR1_motion_potato_left_only-A"]
    assert "5 cm of the line" in by_task["GR1_spatial_unnamed_plate_region-B"]
    assert "the beet and the bowl" in by_task["GR1_semantic_beet-A"]
    assert "the apple and the bowl" in by_task["GR1_semantic_beet-B"]


def test_gr1_replies_report_the_waist(tmp_path):
    """A PolicyIO's e2e_body_state lands in every reply as `body` (GR1: the waist, the view)."""

    class BodyIO(ArmIO):
        def e2e_body_state(self):
            return {"waist_deg": {"yaw_left": 12.5, "pitch_forward": 0.0, "roll": -3.0}}

    _, reply = hand_session(tmp_path, BodyIO)
    assert reply["body"]["waist_deg"]["yaw_left"] == 12.5
    text = RoboCasaGR1PolicyIO.e2e_hand["description"]
    assert "body.waist_deg" in text and "camera" in text and "stops short" in text
