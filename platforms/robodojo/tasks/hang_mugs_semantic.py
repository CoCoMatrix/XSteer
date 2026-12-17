"""Hang three mugs in a visually specified order at the mother's initial poses."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from task.RoboDojo.tasks.hang_mugs import hang_mugs
from transforms3d.quaternions import qinverse, qmult, quat2mat

from platforms.robodojo.snapshot import refresh_cameras_after_state_change
from platforms.robodojo.tasks._mug_order import (
    ROLES,
    HangHistory,
    handle_is_still,
    instruction,
    role_labels,
    validate_order,
)

MUG_LABELS = ("mug0", "mug1", "mug2")
# Offsets are in each hook's functional frame, in metres. They put the
# hook through the handle without initially intersecting its collision mesh.
HANG_FIXTURES = {
    "mug0": (4, (0.02, 0.0, 0.01)),
    "mug1": (5, (0.03, 0.0, 0.005)),
    "mug2": (0, (0.01, 0.0, 0.005)),
}


class hang_mugs_semantic(hang_mugs):
    """Mother: hang_mugs.
    Change: replace mug0 with pumpkin mug 14; keep all initial poses.
    Success: all three mugs released and hung in the requested order, arms home.
    """

    rebuild_on_reset = True

    def __init__(self, config, app, *, mug_order=ROLES, **kwargs):
        self.mug_order = validate_order(mug_order)
        self._sampling = False
        super().__init__(config, app, **kwargs)
        if self.num_envs != 1:
            raise NotImplementedError("Ordered mug history requires one environment")

    def reset(self, seed=None, options=None):
        self._sampling = False
        super().reset(seed=seed, options=options)

    def configure_evaluation(self):
        if self.eval_seed != 0:
            raise ValueError("hang_mugs_semantic currently has layout_set 0 only")
        directory = Path(__file__).resolve().parents[1] / "env/layouts/hang_mugs_semantic"
        files = sorted(directory.glob("*.json"), key=lambda p: int(p.stem))
        if not files:
            raise FileNotFoundError(f"No pinned layouts in {directory}")
        manager = self.seed_manager
        manager.seed_info = {int(p.stem): {"scene_layout": str(p)} for p in files}
        manager.seed_list = sorted(manager.seed_info)
        manager.st_idx, manager.ed_idx, manager.idx = 0, len(files), 0

    def run_reward(self):
        lm = self.scene_manager.layout_manager
        records = lm.get_layout_records(0, "Rigid")
        self.labels = role_labels(records)
        self._bounds = {}
        self._handles = {}
        for r in records:
            if r["label"] in self.labels.values():
                vertices = np.asarray(lm.get_instance_bbox_vertices(r["inst_name"], 0))
                self._bounds[r["label"]] = vertices.min(0), vertices.max(0)
                metadata = lm.get_instance_metadata(env_idx=0, label=r["label"])
                self._handles[r["label"]] = np.asarray(
                    metadata["active"]["functional"]["handle"]["frame"]
                )[:, :3]
        self._checks = {k: self._mug_checks(label)[1:] for k, label in self.labels.items()}
        self._window = max(2, int(np.ceil(0.12 / self.dt)) + 1)
        self._poses = {k: [] for k in self.labels}
        self.history = HangHistory()
        rm = self.reward_manager
        rm.func_parser.hang_mugs_semantic_success = lambda args: float(
            self.get_task_success()["success"]
        )
        rm.check([("hang_mugs_semantic_success", {})])
        self._sampling = True

    def _sample(self, advance=False):
        rm = self.reward_manager
        hands = []
        for arm in ("left_arm", "right_arm"):
            robot = self.robot_manager.get_robot_by_arm_name(arm)
            hand = np.asarray(self.robot_manager.get_real_endpose(robot, is_relative=False)[0])
            hands.append(hand[:3] + quat2mat(hand[3:]) @ [0.145, 0, 0])
        released, stable, mugs = set(), set(), {}
        for k, label in self.labels.items():
            mugs[label] = all(rm.check_once(c, 0) for c in self._checks[k])
            samples = self._poses[k]
            if mugs[label]:
                p, q = pose(self, label)
                local = (np.asarray(hands) - p) @ quat2mat(q)
                clear = (
                    np.min(np.linalg.norm(local - np.clip(local, *self._bounds[label]), axis=1))
                    >= 0.025
                )
                if clear:
                    released.add(k)
                    current = (p + self._handles[label] @ quat2mat(q).T).tolist()
                    if advance:
                        samples.append(current)
                        del samples[: -self._window]
                    if handle_is_still(samples, current, self._window):
                        stable.add(k)
                    continue
            if advance:
                samples.clear()
        return released, stable, mugs

    def sim_step(self, render=True):
        super().sim_step(render=render)
        if self._sampling:
            released, stable, _ = self._sample(advance=True)
            self.history.update(released, stable)

    def get_task_success(self):
        _, stable, mugs = self._sample()
        valid = self.history.evaluate(self.mug_order)
        arms_home = bool(
            self.reward_manager.check_once(self.reward_manager.all_robot_back_to_origin(), 0)
        )
        complete = {k: k in self.history.events and k in stable for k in self.labels}
        success = valid and arms_home and all(complete.values())
        return {
            "success": success,
            "rubric": {
                "success": success,
                "mug_hung": mugs,
                "arms_home": arms_home,
                "order_valid": valid,
                "role_complete": complete,
                "events": deepcopy(self.history.events),
                "role_labels": dict(self.labels),
            },
        }

    def get_task_state(self):
        return {
            "version": 3,
            "labels": dict(self.labels),
            "history": self.history.snapshot(),
            "poses": deepcopy(self._poses),
        }

    def set_task_state(self, state):
        if state["version"] != 3 or state["labels"] != self.labels:
            raise ValueError("Incompatible mug-task snapshot")
        self.history.restore(state["history"])
        self._poses = deepcopy(state["poses"])

    def gen_instruction(self, env_idx):
        return [instruction(self.mug_order)]

    def gen_detailed_instruction(self, env_idx):
        return instruction(self.mug_order)

    def get_score(self):
        self.reward_manager.score([[("hang_mugs_semantic_success", {})]], [100])


def pose(env, label):
    p, q = env.scene_manager.layout_manager.get_instance_pose(
        env_idx=0, label=label, relative=False
    )
    return np.asarray(p, dtype=float), np.asarray(q, dtype=float)


def object_for(env, label):
    lm = env.scene_manager.layout_manager
    name = lm.get_instance_name(env_idx=0, label=label)
    return lm.get_scene_object(0, name)


def set_mug_fixture(env, label, position, orientation):
    """Write a physical-state fixture without changing reward or collision state."""
    obj = object_for(env, label)
    obj.set_world_pose(position=np.asarray(position), orientation=np.asarray(orientation))
    obj.set_linear_velocity(torch.zeros(3))
    obj.set_angular_velocity(torch.zeros(3))


def hang_pose(env, label, hook, *, offset=(0.0, 0.0, 0.0), handle_side=0):
    lm = env.scene_manager.layout_manager
    mug = lm.get_instance_metadata(env_idx=0, label=label)
    rack = lm.get_instance_metadata(env_idx=0, label="cup_holder")
    local_handle = np.asarray(mug["active"]["functional"]["handle"]["frame"][handle_side])
    support = np.asarray(rack["passive"]["functional"]["handle_support_point"]["frame"][hook])
    rp, rq = pose(env, "cup_holder")
    support_q = qmult(rq, support[3:])
    q = qmult(support_q, qinverse(local_handle[3:]))
    target = rp + quat2mat(rq) @ support[:3] + quat2mat(support_q) @ np.asarray(offset)
    return target - quat2mat(q) @ local_handle[:3], q


def settle_fixture(adapter, seconds=1.0):
    """Advance real physics even if the native episode has already succeeded."""
    refresh_cameras_after_state_change(adapter)
    env = adapter.env
    for _ in range(int(np.ceil(seconds / env.dt))):
        env.sim_step(render=True)
    env.reward_manager.step()
    # Native physics renders do not necessarily deliver camera observations.
    # Clear tiled-camera history again so final-only captures have no old-pose ghosts.
    refresh_cameras_after_state_change(adapter)


def solve(adapter, entry):
    """Place handles on distinct hooks, then settle; not a robot motion planner."""
    for role in adapter.env.mug_order:
        label = adapter.env.labels[role]
        hook, offset = HANG_FIXTURES[label]
        p, q = hang_pose(adapter.env, label, hook, offset=offset)
        set_mug_fixture(adapter.env, label, p, q)
        settle_fixture(adapter, 2.0)
    if not adapter.check_success(entry)["success"]:
        raise RuntimeError(f"Hanging fixture failed: {adapter.check_success(entry)}")
