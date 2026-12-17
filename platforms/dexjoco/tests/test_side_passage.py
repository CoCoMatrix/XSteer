"""A full tool and carrying hand must use only the selected guard passage."""

import numpy as np

from platforms.dexjoco.tasks.side_passage import SidePassage


def fact(x, y, *, held=True, collision=False):
    bounds = [[x - 0.02, y - 0.02, 1.1], [x + 0.02, y + 0.02, 1.2]]
    return {"tool_bounds": bounds, "hand_bounds": bounds, "held": held, "collision": collision}


def route(sign):
    return SidePassage(sign, np.array([-0.3, -0.295, 0.9]), np.array([-0.2, -0.275, 1.3]))


def test_both_passages_and_opposite_condition():
    for sign, x in [(-1, -0.4), (1, -0.1)]:
        wanted, other = route(sign), route(-sign)
        for y in [-0.4, -0.285, -0.2]:
            success = wanted.update(fact(x, y))
            other.update(fact(x, y))
        assert success is True
        assert other.failed and not other.update(fact(x, -0.1))


def test_tool_extent_and_hand_extent_are_checked():
    for key in ("tool_bounds", "hand_bounds"):
        tracker = route(-1)
        tracker.update(fact(-0.4, -0.4))
        crossing = fact(-0.4, -0.285)
        crossing[key] = [[-0.42, -0.305, 1.1], [-0.29, -0.265, 1.2]]
        tracker.update(crossing)
        assert tracker.failed


def test_throw_and_guard_collision_fail():
    for crossing in (fact(-0.4, -0.285, held=False), fact(-0.4, -0.285, collision=True)):
        tracker = route(-1)
        tracker.update(fact(-0.4, -0.4))
        tracker.update(crossing)
        assert tracker.failed
        assert not tracker.update(fact(-0.4, -0.2))


def test_returning_through_wrong_side_latches_failure():
    tracker = route(-1)
    for y in [-0.4, -0.285, -0.2]:
        tracker.update(fact(-0.4, y))
    assert tracker.crossed and not tracker.failed
    tracker.update(fact(-0.1, -0.2))
    tracker.update(fact(-0.1, -0.285))
    assert tracker.failed
