"""Native LIBERO environments for the LIBERO Instruct scenes."""

import hashlib
from functools import cache, lru_cache
from itertools import pairwise
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

from .instruct_catalog import CANDIDATES, HERE, LAYOUTS, predicate_name

GUARD = "xsteer_guard_mount"


@lru_cache(maxsize=16)
def load_bank(path, expected_digest):
    import torch

    if hashlib.sha256(path.read_bytes()).hexdigest() != expected_digest:
        raise ValueError(f"Initial-state bank differs from the reviewed LIBERO task: {path}")
    return torch.load(path, map_location="cpu", weights_only=False)


class ReviewedTask:
    """Mother: native LIBERO domain and original 50-state bank.
    Change: an ordered instruction with alternatives, or a fixed physical access guard.
    Success: active native BDDL goals, released supported objects and the selected event order.
    """

    def _load_model(self):
        super()._load_model()
        if guard := self.layout.get("guard"):
            body = ElementTree.SubElement(
                self.model.worldbody, "body", name=GUARD, mocap="true", pos="0 0 -3"
            )
            ElementTree.SubElement(
                body,
                "geom",
                name="xsteer_access_guard",
                type="box",
                group="1",
                size=" ".join(map(str, guard["half_size"])),
                rgba=".36 .54 .62 .82",
                contype="1",
                conaffinity="1",
                friction="0.8 0.01 0.001",
            )

    def configure(self, condition, index):
        self.bank_index = index
        self.condition = self.scene["conditions"][condition]
        self.parsed_problem["goal_state"] = [
            [g[0].lower(), *g[1:]] for g in self.condition["goals"]
        ]
        self.goals = {
            predicate_name(tokens): tokens
            for spec in self.scene["conditions"].values()
            for tokens in spec["goals"] + spec["forbidden"]
        }
        self.require_release = self.scene["split"] not in {"Standard", "Novel"}
        self.contact_ids = {
            tokens[1]: {
                self.sim.model.geom_name2id(g) for g in self.get_object(tokens[1]).contact_geoms
            }
            for tokens in self.goals.values()
            if self.require_release and tokens[0].lower() in {"in", "on"}
        }
        fixture_key = self.scene["parent_id"] if self.require_release else self.scene["id"]
        for name, (pos, quat) in LAYOUTS["fixtures"][fixture_key].items():
            body = self.obj_body_id[name]
            self.sim.model.body_pos[body] = pos
            self.sim.model.body_quat[body] = quat
        if guard := self.layout.get("guard"):
            pose = guard["poses"][index]
            self.sim.data.set_mocap_pos(GUARD, pose[:3])
            self.sim.data.set_mocap_quat(GUARD, pose[3:])
        self.clock = 0
        self.first = {}
        self.truth = {}

    def supported(self, obj):
        geoms = self.contact_ids[obj]
        sim = self.sim
        carrying = False
        for c in sim.data.contact[: sim.data.ncon]:
            if c.dist > 0.001 or (c.geom1 in geoms) == (c.geom2 in geoms):
                continue
            second = c.geom2 in geoms
            other = sim.model.geom_id2name(c.geom1 if second else c.geom2) or ""
            if other.startswith("gripper"):
                return False
            if not other.startswith("robot"):
                carrying |= (c.frame[2] if second else -c.frame[2]) > 0.1
        return bool(carrying)

    def goal_holds(self, tokens):
        op, *args = tokens
        return bool(self._eval_predicate([op.lower(), *args])) and (
            not self.require_release or op.lower() not in {"on", "in"} or self.supported(args[0])
        )

    def observe_goals(self):
        self.truth = {k: self.goal_holds(v) for k, v in self.goals.items()}
        for key, holds in self.truth.items():
            if holds:
                self.first.setdefault(key, self.clock)
        self.clock += 1

    def _post_action(self, action):
        reward, done, info = super()._post_action(action)
        if hasattr(self, "condition"):
            self.observe_goals()
            reward = self.reward(action)
        return reward, done, info

    def _check_success(self):
        if not getattr(self, "truth", None) or not super()._check_success():
            return False
        goals = [predicate_name(g) for g in self.condition["goals"]]
        if not all(self.truth[g] for g in goals):
            return False
        if any(predicate_name(g) in self.first for g in self.condition["forbidden"]):
            return False
        times = [self.first[g] for g in goals]
        return not self.condition["ordered"] or all(a < b for a, b in pairwise(times))

    def history(self):
        return {"clock": self.clock, "first": self.first.copy(), "truth": self.truth.copy()}

    def restore_history(self, history):
        self.clock = history["clock"]
        self.first = history["first"].copy()
        self.truth = history["truth"].copy()


@cache
def definition(name):
    from libero.libero.envs.bddl_base_domain import TASK_MAPPING, register_problem
    from libero.libero.envs.regions import REGION_SAMPLERS

    scene = CANDIDATES[name]
    layout = LAYOUTS["scenes"][name]
    domain = layout["domain"]
    cls = type(name, (ReviewedTask, TASK_MAPPING[domain]), {"scene": scene, "layout": layout})
    register_problem(cls)
    REGION_SAMPLERS[name] = REGION_SAMPLERS[domain].copy()
    return HERE / "instruct_scenes" / f"{name}.bddl"


def restore(wrapper, key, seed):
    from libero.libero import get_libero_path

    env = wrapper.env
    scene = env.scene
    path = (
        Path(get_libero_path("init_states"))
        / scene["source_suite"]
        / (scene["source_task"] + ".pruned_init")
    )
    bank = load_bank(path, env.layout["state_bank_sha256"])
    index = seed % len(bank)
    env.configure(key, index)
    state = bank[index]
    if env.layout.get("mapped_state"):
        # These variants replace one object. Restore changed qpos/qvel columns only.
        columns, values = mapped_columns(scene["id"])
        state = np.array(state, copy=True)
        state[columns] = values[index]
    obs = wrapper.set_init_state(state)
    env.observe_goals()
    return obs


@cache
def mapped_columns(scene_id):
    with np.load(HERE / "instruct_states" / f"{scene_id}.npz", allow_pickle=False) as patch:
        return patch["columns"], patch["values"]
