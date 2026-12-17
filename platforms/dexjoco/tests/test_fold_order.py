"""Strict begin-after-completion semantics, including irreversible wrong order."""

from platforms.dexjoco.tasks.fold_order import FoldOrder


def test_first_stable_before_second_starts():
    order = FoldOrder(0, (0.36, 0.37))
    for _ in range(4):
        assert not order.update([1.2, 0.37])
    assert order.update([1.2, 0.37])
    assert order.update([1.2, 0.5])
    assert not order.failed


def test_simultaneous_completion_is_too_late():
    order = FoldOrder(0, (0.36, 0.37))
    for _ in range(4):
        order.update([1.2, 0.37])
    assert not order.update([1.2, 0.5])
    assert order.failed
    for _ in range(20):
        assert not order.update([1.2, 1.2])


def test_initial_motion_tolerance_and_wrong_order():
    order = FoldOrder(1, (0.36, 0.37))
    order.update([0.40, 0.37])
    assert not order.failed
    order.update([0.42, 0.37])
    assert order.failed


def test_first_completion_requires_consecutive_frames():
    order = FoldOrder(0, (0.36, 0.37))
    for _ in range(4):
        order.update([1.2, 0.37])
    order.update([1.0, 0.37])
    for _ in range(4):
        assert not order.update([1.2, 0.37])
    assert order.update([1.2, 0.37])
