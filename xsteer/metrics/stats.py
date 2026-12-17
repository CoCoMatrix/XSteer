"""Shared metrics. Every track reports through these functions."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable

# A trial record: (group_key, condition_id, success). group_key identifies one
# counterfactual unit (same scene + seed); conditions are its mutually exclusive targets.
Trial = tuple[str, str, bool]


def wilson_ci(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n <= 0:
        return 0.0, 1.0
    p = successes / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def _rates(trials: Iterable[Trial]) -> dict[str, dict[str, float]]:
    counts: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for group, cond, ok in trials:
        counts[group][cond][0] += int(ok)
        counts[group][cond][1] += 1
    return {g: {c: s / n for c, (s, n) in conds.items()} for g, conds in counts.items()}


def pair_solved_rate(trials: Iterable[Trial], threshold: float = 1.0) -> float:
    """Fraction of groups where every condition reaches ``threshold`` success rate.

    threshold=1.0 with one trial per condition is the strict version; GR00T 2 used 2/3
    with three trials per condition.
    """
    rates = _rates(trials)
    if not rates:
        return 0.0
    solved = sum(all(r >= threshold for r in conds.values()) for conds in rates.values())
    return solved / len(rates)


def one_sided_success_share(trials: Iterable[Trial]) -> float:
    """Among successful trials, the share whose group-mates all have zero success.

    High values mean the system repeats one default behavior regardless of the condition.
    """
    trials = list(trials)
    rates = _rates(trials)
    successes = [(g, c) for g, c, ok in trials if ok]
    if not successes:
        return 0.0
    one_sided = sum(
        all(r == 0.0 for other, r in rates[g].items() if other != c) and len(rates[g]) > 1
        for g, c in successes
    )
    return one_sided / len(successes)
