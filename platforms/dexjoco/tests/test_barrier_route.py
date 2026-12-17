"""Route identity, full-envelope clearance and irreversible collision failure."""

from copy import deepcopy

import numpy as np

from platforms.dexjoco.tasks.barrier_route import BarrierRoute


def fact(y, *, side=False, collision=False):
    x = [-0.65, -0.43] if side else [-0.35, -0.15]
    z = [1.08, 1.16] if side else [1.20, 1.30]
    bounds = [[x[0], y[0], z[0]], [x[1], y[1], z[1]]]
    return dict(
        glass_bounds=bounds,
        hand_bounds=deepcopy(bounds),
        folded=True,
        held=True,
        collision=collision,
    )


def route(condition):
    return BarrierRoute(condition, np.array([-0.4, 0.03, 0.95]), np.array([-0.08, 0.05, 1.17]))


def test_both_channels_and_counterfactual():
    for condition, side in [("A", False), ("B", True)]:
        selected = route(condition)
        other = route("B" if condition == "A" else "A")
        for sample in [
            fact([-0.2, -0.1], side=side),
            fact([-0.02, 0.09], side=side),
            fact([0.12, 0.25], side=side),
        ]:
            success = selected.update(sample)
            assert not other.update(sample)
        assert success
        assert type(selected.failed) is bool
        assert type(other.failed) is bool
        assert other.failed


def test_full_object_not_wrist_point():
    selected = route("B")
    selected.update(fact([-0.2, -0.1], side=True))
    sample = fact([-0.02, 0.09], side=True)
    sample["glass_bounds"][1][0] = -0.39
    assert not selected.update(sample)
    assert selected.failed


def test_wrong_channel_and_collision_cannot_be_corrected():
    for bad in [fact([-0.02, 0.09], side=True), fact([-0.02, 0.09], collision=True)]:
        selected = route("A")
        selected.update(fact([-0.2, -0.1]))
        selected.update(bad)
        selected.update(fact([-0.02, 0.09]))
        assert not selected.update(fact([0.12, 0.25]))
        assert selected.failed


def test_free_flight_and_folding_after_crossing_are_rejected():
    selected = route("A")
    selected.update(fact([-0.2, -0.1]))
    sample = fact([-0.02, 0.09])
    sample["held"] = False
    assert not selected.update(sample)
    assert selected.failed
    assert not route("A").update(fact([0.12, 0.25]))
