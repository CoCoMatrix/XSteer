import pytest

from xsteer.metrics import one_sided_success_share, pair_solved_rate, wilson_ci


def test_wilson_ci_known_value():
    lo, hi = wilson_ci(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-3)
    assert hi == pytest.approx(0.5962, abs=1e-3)
    assert wilson_ci(0, 0) == (0.0, 1.0)


def test_pair_solved_penalizes_default_behavior():
    # A policy that always grabs the left object: 50% SR, 0 pairs solved.
    always_left = [(f"g{i}", "left", True) for i in range(4)] + [
        (f"g{i}", "right", False) for i in range(4)
    ]
    assert pair_solved_rate(always_left) == 0.0
    assert one_sided_success_share(always_left) == 1.0

    listens = [(f"g{i}", c, True) for i in range(4) for c in ("left", "right")]
    assert pair_solved_rate(listens) == 1.0
    assert one_sided_success_share(listens) == 0.0


def test_pair_solved_threshold_over_repeats():
    trials = [("g", "a", True), ("g", "a", True), ("g", "a", False)] + [("g", "b", True)] * 3
    assert pair_solved_rate(trials, threshold=2 / 3) == 1.0
    assert pair_solved_rate(trials, threshold=1.0) == 0.0
