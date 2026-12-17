"""Protocol tests using real classes and synthetic states, not policy feasibility tests."""

from types import SimpleNamespace

import pytest

pytest.importorskip("robocasa")
from robocasa.models.objects.kitchen_object_utils import OBJ_CATEGORIES
from robosuite.environments.base import REGISTERED_ENVS

from platforms.robocasa365.tasks import common
from platforms.robocasa365.tasks import semantic_cabinet as sc
from platforms.robocasa365.variants.instruct.semantic import build


def make_env():
    env = object.__new__(sc.PickPlaceCounterToCabinet_semantic_lobster)
    env.target = "novel"
    return env


def test_five_registrations_and_review_pairs():
    entries = build()
    assert len(entries) == 10
    for category in sc.CATEGORIES:
        name = f"PickPlaceCounterToCabinet_semantic_{category}"
        assert REGISTERED_ENVS[name].category == category
        a, b = [e for e in entries if e.task == name]
        assert a.seeds == b.seeds
        assert a.counterfactual_group == b.counterfactual_group
        assert a.task_kwargs == {"target": "novel"}
        assert b.task_kwargs == {"target": "apple"}


def test_sampling_independent_of_instruction(monkeypatch):
    monkeypatch.setattr(
        sc, "OBJ_CATEGORIES", {"lobster": {"aigen": SimpleNamespace(mjcf_paths=["model.xml"])}}
    )
    env = make_env()
    env.counter, env.cab = "counter", "cab"
    a = env._get_obj_cfgs()
    env.target = "apple"
    assert a == env._get_obj_cfgs()
    assert [c["obj_groups"] for c in a] == ["lobster", "apple"]
    monkeypatch.setattr(sc.PickPlaceCounterToCabinet, "sample_object", lambda self, g, **kw: kw)
    assert env.sample_object("lobster")["obj_registries"] == ["aigen"]
    assert env.sample_object("apple")["obj_registries"] == ["objaverse"]


@pytest.mark.parametrize(
    ("target", "selected", "other"), [("novel", "obj", "apple"), ("apple", "apple", "obj")]
)
def test_only_the_named_category_may_satisfy_the_native_goal(monkeypatch, target, selected, other):
    env = make_env()
    env.target = target
    env.cab = "cab"
    inside = {other}
    far = {selected, other}
    monkeypatch.setattr(
        common.OU, "obj_inside_of", lambda _, name, cab: cab == "cab" and name in inside
    )
    monkeypatch.setattr(common.OU, "gripper_obj_far", lambda _, name: name in far)

    assert not env._check_success()
    inside.add(selected)
    assert not env._check_success()
    far.remove(other)
    assert not env._check_success()
    inside.remove(other)
    assert env._check_success()
    far.remove(selected)
    assert not env._check_success()


def test_missing_semantic_meshes_name_the_category(monkeypatch):
    monkeypatch.setitem(OBJ_CATEGORIES, "lobster", {})
    monkeypatch.setattr(sc.PickPlaceCounterToCabinet, "sample_object", lambda *args, **kwargs: None)
    with pytest.raises(FileNotFoundError, match="lobster.*install_semantic_assets"):
        make_env().sample_object("lobster")
