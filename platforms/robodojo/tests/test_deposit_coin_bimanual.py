"""Regression checks for the IK wrap observed during physical handover withdrawal."""

import numpy as np
import pytest

from platforms.robodojo.tasks._motion_robot import (
    BimanualController,
    ExpertFailure,
    RobotController,
    continuous_joint_solution,
)


def test_withdrawal_uses_equivalent_angle_without_a_full_turn():
    solution = np.array([6.214])
    result = continuous_joint_solution(solution, [-0.109], [[-2 * np.pi, 2 * np.pi]])
    np.testing.assert_allclose(result, [6.214 - 2 * np.pi])
    np.testing.assert_allclose(np.sin(result), np.sin(solution))
    np.testing.assert_allclose(np.cos(result), np.cos(solution))
    np.testing.assert_array_equal(solution, [6.214])


def test_equivalent_angle_never_changes_native_joint_limits():
    result = continuous_joint_solution([6.214], [0.0], [[0.0, 2 * np.pi]])
    np.testing.assert_array_equal(result, [6.214])


def test_unreachable_joint_angle_is_rejected():
    with pytest.raises(ExpertFailure, match="within native limits"):
        continuous_joint_solution([1.0], [0.0], [[-0.1, 0.1]])


def branch_test_expert():
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    limits = MagicMock()
    limits.__getitem__.return_value.cpu.return_value.numpy.return_value = np.tile(
        [-2 * np.pi, 2 * np.pi], (6, 1)
    )
    expert = object.__new__(BimanualController)
    expert.robot = SimpleNamespace(arm_joint_indices=list(range(6)))
    expert.rm = SimpleNamespace(
        robot_key=[SimpleNamespace(data=SimpleNamespace(joint_pos_limits=limits))],
        robot_list=[expert.robot],
    )
    expert.adapter = SimpleNamespace(noop_action=lambda: np.zeros(14))
    expert.offset = 0
    expert.tcp = lambda: np.eye(4)
    expert.metrics = {}
    return expert


def test_small_tcp_move_retries_a_discontinuous_native_ik_branch(monkeypatch):
    # Regression: planning queries exposed a different IK branch during withdrawal.
    solutions = iter([np.full(6, 3.0), np.full(6, 0.1)])
    monkeypatch.setattr(RobotController, "ik", lambda self, target: next(solutions))
    expert = branch_test_expert()
    target = np.eye(4)
    target[0, 3] = 0.01
    np.testing.assert_allclose(expert.ik(target), np.full(6, 0.1))
    assert expert.metrics["ik_discontinuous_branches_rejected"] == 1


def test_small_tcp_move_never_executes_only_available_discontinuous_branch(monkeypatch):
    monkeypatch.setattr(RobotController, "ik", lambda self, target: np.full(6, 3.0))
    expert = branch_test_expert()
    with pytest.raises(ExpertFailure, match="no continuous branch"):
        expert.ik(np.eye(4))
    assert expert.metrics["ik_discontinuous_branches_rejected"] == 8


@pytest.mark.parametrize("success", [True, False])
def test_native_success_at_budget_is_not_overwritten_by_redundant_hold(success):
    from types import SimpleNamespace

    expert = object.__new__(BimanualController)
    expert.steps = 298
    expert.env = SimpleNamespace(step_lim=300, end_flag=[False])
    expert.entry = object()
    expert.phase = "return_home"
    expert.adapter = SimpleNamespace(check_success=lambda entry: {"success": success})
    if success:
        expert.command(np.zeros(14))  # Must not attempt another simulator step.
        assert expert.steps == 298
    else:
        with pytest.raises(ExpertFailure, match="action budget"):
            expert.command(np.zeros(14))


def test_contrast_requires_verified_and_consistent_handover_roles():
    from platforms.robodojo.tools.compare_deposit_coin_paths import verified_handover_pair

    right = {"handover_verified": True, "donor_arm": "right", "receiver_arm": "left"}
    left = {"handover_verified": True, "donor_arm": "left", "receiver_arm": "right"}
    assert verified_handover_pair(right, right, "right")
    assert verified_handover_pair(left, left)
    assert not verified_handover_pair(left, left, "right")
    assert not verified_handover_pair(right, left)
    assert not verified_handover_pair(right, {**right, "handover_verified": False})
    assert not verified_handover_pair(right, {**right, "receiver_arm": "right"})
