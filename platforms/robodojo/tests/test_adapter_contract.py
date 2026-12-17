"""CPU checks for the action boundary; physics parity is validated in Isaac Sim."""

import numpy as np
import pytest

from platforms.robodojo.adapter import RoboDojoAdapter


def test_absolute_action_layout_preserves_arm_and_gripper_order():
    action = np.array(
        [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.25, -0.1, -0.2, -0.3, -0.4, -0.5, -0.6, 0.75]
    )
    native = RoboDojoAdapter.native_action(action)
    assert native == {
        "left_arm_joint_state": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
        "left_ee_joint_state": [0.25],
        "right_arm_joint_state": [-0.1, -0.2, -0.3, -0.4, -0.5, -0.6],
        "right_ee_joint_state": [0.75],
    }
    native["left_arm_joint_state"][0] = 99
    assert action[0] == 0.1


@pytest.mark.parametrize(
    "action",
    [
        np.zeros(13),
        np.zeros((1, 14)),
        np.full(14, np.nan),
        np.full(14, np.inf),
        np.full(14, -1),
        np.full(14, 2),
    ],
)
def test_bad_action_rejected_before_simulation(action):
    with pytest.raises(ValueError):
        RoboDojoAdapter.native_action(action)


def test_requires_reset_without_importing_isaac():
    adapter = RoboDojoAdapter()
    for method in (adapter.frame, adapter.noop_action, adapter.privileged_state):
        with pytest.raises(RuntimeError, match="reset"):
            method()
    with pytest.raises(RuntimeError, match="reset"):
        adapter.step(np.zeros(14))


def test_ik_guard_takes_the_whole_turn_nearest_the_last_target():
    from platforms.robodojo.adapter import choose_continuous, nearest_equivalent

    ref = np.array([0.1, 0.5, -0.4, 1.0, 0.0, 3.0])
    # a whole turn away from the last target, within the wrist limit: taken
    q = ref + np.array([0.02, 0, 0, 0, 0, -2 * np.pi + 0.05])
    assert nearest_equivalent(q, ref)[5] == pytest.approx(3.05)
    # past the limit (3.18 rad = -3.10 + 2 pi): only a near full turn back gets there
    ref[5] = 3.10
    q = ref.copy()
    q[5] = -3.10
    assert nearest_equivalent(q, ref)[5] == pytest.approx(-3.10)
    joints, reason = choose_continuous([q], ref, max_jump=0.5)
    assert joints is None and reason == "wrist_limit"
    # the same turn is fine on an unlimited joint: base joint shifted a whole turn back
    q = ref + np.array([2 * np.pi + 0.05, 0, 0, 0, 0, 0])
    joints, reason = choose_continuous([q], ref, max_jump=0.5)
    assert reason is None and joints[0] == pytest.approx(0.15)


def test_ik_guard_prefers_the_closest_solution_and_names_a_flip():
    from platforms.robodojo.adapter import choose_continuous

    ref = np.zeros(6)
    far = np.array([0.0, 0.0, 0.0, 2.6, 0.0, 0.0])
    near = np.array([0.05, 0.1, 0.0, 0.0, -0.1, 0.0])
    joints, reason = choose_continuous([far, near], ref, max_jump=0.5)
    assert reason is None and joints == pytest.approx(near)
    assert choose_continuous([far], ref, max_jump=0.5) == (None, "flip")
    assert choose_continuous([], ref, max_jump=0.5) == (None, "unreachable")


def test_finish_checks_are_found_in_nested_native_check_lists():
    from platforms.robodojo.adapter import _finish_checks_in

    checks = [[("is_A_up_B", {"label_A": "bowl"}), {"and": [("all_robot_back_to_origin", {})]}]]
    assert _finish_checks_in(checks) == {"arms_home"}
    assert _finish_checks_in([[("is_all_gripper_open", {})], []]) == {"grippers_open"}
    assert _finish_checks_in([[("is_A_up_B", {})]]) == set()
