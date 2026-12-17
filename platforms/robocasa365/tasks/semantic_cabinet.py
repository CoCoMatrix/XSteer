"""Semantic cabinet placements with a familiar-word apple control."""

import numpy as np
from robocasa.environments.kitchen.atomic.kitchen_pick_place import PickPlaceCounterToCabinet
from robocasa.models.objects.kitchen_object_utils import OBJ_CATEGORIES
from robocasa.utils import object_utils as OU

from ..proposal_catalog import SEMANTIC_CATEGORIES as CATEGORIES
from .common import SettledReset, cabinet_success


class SemanticCounterToCabinet(SettledReset, PickPlaceCounterToCabinet):
    """Shared implementation; instantiate one of the five registered subclasses."""

    category = None

    def __init__(self, target="novel", **kwargs):
        if self.category not in CATEGORIES:
            raise ValueError("Use a concrete semantic category task")
        if target not in ("novel", "apple"):
            raise ValueError("target must be 'novel' or 'apple'")
        self.target = target
        super().__init__(**kwargs)

    @property
    def target_name(self):
        return "obj" if self.target == "novel" else "apple"

    def _get_obj_cfgs(self):
        # Never branch sampling on target: A/B have identical XML and initial states.
        return [
            dict(
                name=name,
                obj_groups=category,
                graspable=True,
                placement=dict(
                    fixture=self.counter,
                    sample_region_kwargs=dict(ref=self.cab),
                    size=(0.22, 0.25),
                    pos=("ref", -1.0),
                    offset=(offset, 0.10),
                ),
            )
            for name, category, offset in (
                ("obj", self.category, -0.18),
                ("apple", "apple", 0.18),
            )
        ]

    def sample_object(self, groups, **kwargs):
        # Upstream create_obj does not forward per-object obj_registries from cfg.
        if groups == self.category:
            assets = OBJ_CATEGORIES.get(self.category, {}).get("aigen")
            if assets is None or not assets.mjcf_paths:
                raise FileNotFoundError(
                    f"Missing official RoboCasa365 Semantic assets for {self.category!r}. "
                    "Run platforms/robocasa365/env/install_semantic_assets.py with the "
                    "official assets directory."
                )
            kwargs["obj_registries"] = ["aigen"]
        elif groups == "apple":
            kwargs["obj_registries"] = ["objaverse"]
        return super().sample_object(groups, **kwargs)

    def get_ep_meta(self):
        category = self.category if self.target == "novel" else "apple"
        return {
            **super().get_ep_meta(),
            "lang": f"Put the {category} in the cabinet.",
            "semantic_candidate": self.category,
            "semantic_target": self.target,
            "semantic_status": "draft_pending_D0_and_policy_pilot",
        }

    def _check_success(self):
        target = self.target_name
        other = "apple" if target == "obj" else "obj"
        return cabinet_success(self, target, self.cab) and not OU.obj_inside_of(
            self, other, self.cab
        )


class PickPlaceCounterToCabinet_semantic_lobster(SemanticCounterToCabinet):
    """Mother task: PickPlaceCounterToCabinet.
    Change: a lobster and an apple share the source counter.
    Success: native PickPlaceCounterToCabinet success + exclusive named category at the endpoint.
    """

    category = "lobster"


class PickPlaceCounterToCabinet_semantic_artichoke(SemanticCounterToCabinet):
    """Mother task: PickPlaceCounterToCabinet.
    Change: an artichoke and an apple share the source counter.
    Success: native PickPlaceCounterToCabinet success + exclusive named category at the endpoint.
    """

    category = "artichoke"


class PickPlaceCounterToCabinet_semantic_pomegranate(SemanticCounterToCabinet):
    """Mother task: PickPlaceCounterToCabinet.
    Change: a pomegranate and an apple share the source counter.
    Success: native PickPlaceCounterToCabinet success + exclusive named category at the endpoint.
    """

    category = "pomegranate"


class PickPlaceCounterToCabinet_semantic_apricot(SemanticCounterToCabinet):
    """Mother task: PickPlaceCounterToCabinet.
    Change: an apricot and an apple share the source counter.
    Success: native PickPlaceCounterToCabinet success + exclusive named category at the endpoint.
    """

    category = "apricot"


class PickPlaceCounterToCabinet_semantic_radish(SemanticCounterToCabinet):
    """Mother task: PickPlaceCounterToCabinet.
    Change: a radish and an apple share the source counter.
    Success: native PickPlaceCounterToCabinet success + exclusive named category at the endpoint.
    """

    category = "radish"


def solve(adapter, entry):
    """Predicate smoke solver via state placement, NOT a robot policy or pick/place demo."""
    env = adapter.env
    obj = env.objects[env.target_name]
    origin, px, py, _ = next(iter(env.cab.get_int_sites(relative=False).values()))
    center = (px + py) / 2
    center[2] = origin[2] - obj.bottom_offset[2] + 0.003
    env.sim.data.set_joint_qpos(obj.joints[0], np.r_[center, 1, 0, 0, 0])
    env.sim.data.set_joint_qvel(obj.joints[0], np.zeros(6))
    env.sim.forward()
    for _ in range(50):
        adapter.step(adapter.noop_action())
        if env._check_success():
            break
