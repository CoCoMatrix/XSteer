"""Collision and selection regressions for obstacle-dependent transport planning."""

import numpy as np
import pytest

from platforms.robodojo.tasks._motion_robot import ExpertFailure
from platforms.robodojo.tasks.deposit_coin_motion import (
    choose_transport_lift,
    choose_transport_waypoint,
    swept_spheres_clear,
)


def path_at_height(height):
    return np.array([[[-0.1, 0, height, 0.01]], [[0.1, 0, height, 0.01]]])


def test_sweep_detects_collision_between_clear_endpoints():
    assert not swept_spheres_clear(
        path_at_height(0.05), np.array([-0.01, -0.02, 0]), np.array([0.01, 0.02, 0.1])
    )


def test_obstacle_height_changes_selected_route_without_manual_lift():
    def predict(lift):
        return [path_at_height(0.1 + lift)]

    lo = np.array([-0.01, -0.02, 0])
    short, _ = choose_transport_lift(predict, lo, np.array([0.01, 0.02, 0.1]))
    tall, _ = choose_transport_lift(predict, lo, np.array([0.01, 0.02, 0.12]))
    assert short > 0
    assert tall == pytest.approx(short + 0.02)


def test_nonblocking_obstacle_preserves_original_route():
    lift, candidates = choose_transport_lift(
        lambda lift: [path_at_height(0.1 + lift)],
        np.array([-0.01, 0.5, 0]),
        np.array([0.01, 0.6, 0.3]),
    )
    assert lift == 0
    assert len(candidates) == 1


def test_unreachable_clear_path_is_not_selected():
    def predict(lift):
        if lift == 0:
            raise ExpertFailure("IK failed")
        return [path_at_height(0.3 + lift)]

    lift, candidates = choose_transport_lift(
        predict, np.array([-0.01, -0.02, 0]), np.array([0.01, 0.02, 0.1])
    )
    assert lift == 0.005
    assert candidates[0]["reachable"] is False


def test_blocked_search_fails_without_silently_replaying_original_route():
    with pytest.raises(ExpertFailure, match="No clear reachable") as error:
        choose_transport_lift(
            lambda lift: [path_at_height(0.1 + lift)],
            np.array([-0.01, -0.02, 0]),
            np.array([0.01, 0.02, 0.4]),
            max_lift=0.08,
        )
    assert len(error.value.candidates) == 17


def test_tall_obstacle_selects_front_route_when_higher_poses_are_unreachable():
    def predict(lift, shift):
        if lift > 0.02:
            raise ExpertFailure("Upright pose unreachable")
        path = path_at_height(0.1 + lift)
        path[:, :, 1] -= shift
        return [path]

    lift, shift, candidates = choose_transport_waypoint(
        predict, np.array([-0.01, -0.02, 0]), np.array([0.01, 0.02, 0.4])
    )
    assert lift == 0
    assert shift == 0.04
    assert candidates[-1]["obstacle_clear"] is True


def test_height_solution_keeps_existing_route_without_unnecessary_front_detour():
    lift, shift, _ = choose_transport_waypoint(
        lambda lift, shift: [path_at_height(0.1 + lift)],
        np.array([-0.01, -0.02, 0]),
        np.array([0.01, 0.02, 0.1]),
    )
    assert lift > 0
    assert shift == 0
