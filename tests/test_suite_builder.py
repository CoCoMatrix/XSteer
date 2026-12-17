import numpy as np
import pytest

from platforms._template.predicates import PREDICATES
from xsteer.platform import PrivilegedState
from xsteer.suite_builder import build_suite, collect_entries


def test_template_variants_build_a_valid_suite():
    suite = build_suite("_template", "dev")
    assert [e.entry_id for e in suite.entries] == [
        "template-spatial-left-mug",
        "template-spatial-right-mug",
    ]
    assert [(e.task, e.task_kwargs, e.success_predicate) for e in suite.entries] == [
        ("TwoMugs", {"side": "left"}, None),
        ("TwoMugs", {"side": "right"}, None),
    ]


def test_unregistered_step_predicate_is_rejected(monkeypatch):
    monkeypatch.delitem(PREDICATES, "right_mug_in_cabinet")
    with pytest.raises(ValueError, match="right_mug_in_cabinet"):
        build_suite("_template", "dev")


def test_unregistered_explicit_success_predicate_is_rejected(monkeypatch):
    entries = collect_entries("_template")
    entries[0].success_predicate = "custom_success"
    monkeypatch.setattr("xsteer.suite_builder.collect_entries", lambda _: entries)
    with pytest.raises(ValueError, match="custom_success"):
        build_suite("_template", "dev")


def test_template_predicate_reads_privileged_state():
    entry = build_suite("_template", "dev").entries[0]
    inside = np.array([0.7, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    outside = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    state = PrivilegedState(
        t=0,
        ee_pose={},
        gripper={},
        cameras={},
        object_pose={"mug_left": inside, "mug_right": outside},
    )
    assert PREDICATES["left_mug_in_cabinet"](state, entry)
    assert not PREDICATES["right_mug_in_cabinet"](state, entry)


def test_a_frozen_suite_refuses_candidate_entries(monkeypatch):
    """Only main promotes entries, so a suite version cannot be cut from unreviewed ones."""
    entries = collect_entries("_template")
    assert entries, "the template platform should ship at least one entry"
    # keep the whole counterfactual group, only the first entry stays unreviewed
    patched = [entries[0].model_copy(update={"acceptance": "candidate"}), *entries[1:]]
    monkeypatch.setattr("xsteer.suite_builder.collect_entries", lambda platform: patched)
    build_suite("_template", "dev")  # dev keeps collecting candidates
    with pytest.raises(ValueError, match="accepted entries only"):
        build_suite("_template", "v0.0")
