"""Motion scene variants must not be counted as same-scene language pairs."""

from collections import Counter

from platforms.robotwin.variants.instruct.motion import build


def test_motion_candidates_keep_the_six_reviewed_designs():
    entries = build()
    assert len(entries) == 11
    assert {e.entry_id.removesuffix("-mirror") for e in entries} == {
        f"RT-MOT-{i:03}" for i in (1, 2, 3, 6, 8, 10)
    }
    assert Counter(e.factor_tags[0] for e in entries) == {
        "trajectory": 8,
        "arm": 2,
        "grasp_point": 1,
    }
    assert all(e.counterfactual_group is None for e in entries)
    assert all(e.acceptance.value == "accepted" for e in entries)
    assert all(e.seeds == [100000, 100001] for e in entries)
    assert all(e.split.value == "motion" for e in entries)
