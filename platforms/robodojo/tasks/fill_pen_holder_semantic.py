"""Semantic pen-type order with the native holder-lifting and insertion workflow."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from task.RoboDojo.tasks.fill_pen_holder import fill_pen_holder
from transforms3d.quaternions import qinverse, qmult, quat2mat

from platforms.robodojo.adapter import as_numpy
from platforms.robodojo.snapshot import refresh_cameras_after_state_change
from platforms.robodojo.tasks._pen_insertion_order import (
    PEN_TYPES,
    InsertionHistory,
    instruction,
    quiet_relative_poses,
    validate_order,
)


class fill_pen_holder_semantic(fill_pen_holder):
    """Mother: fill_pen_holder. Change: semantic references order the two pen types.

    Keep one hand holding the upright holder while the other inserts the pens.
    Success retains native pen insertion/orientation checks and adds temporal
    ordering, released stable pens, and an upright holder returned to the table.
    """

    # Native soft reset changes settled object poses on a repeated seed.
    # Rebuild to satisfy exact repeat-reset checks without weakening stability.
    rebuild_on_reset = True

    def __init__(self, config, app, *, category_order=PEN_TYPES, **kwargs):
        self.category_order = validate_order(category_order)
        self.insertion_history = None
        self._sampling = False
        super().__init__(config, app, **kwargs)
        if self.num_envs != 1:
            raise NotImplementedError("Ordered pen insertion supports one environment")

    def configure_evaluation(self):
        if self.eval_seed != 0:
            raise ValueError("fill_pen_holder_semantic currently has layout_set 0 only")
        directory = Path(__file__).resolve().parents[1] / "env/layouts/fill_pen_holder_semantic"
        files = sorted(directory.glob("*.json"), key=lambda p: int(p.stem))
        if not files:
            raise FileNotFoundError(f"No pinned layouts in {directory}")
        manager = self.seed_manager
        manager.seed_info = {int(p.stem): {"scene_layout": str(p)} for p in files}
        manager.seed_list = sorted(manager.seed_info)
        manager.st_idx, manager.ed_idx, manager.idx = 0, len(files), 0

    def reset(self, seed=None, options=None):
        self._sampling = False
        self.insertion_history = None
        super().reset(seed=seed, options=options)

    def run_reward(self):
        lm = self.scene_manager.layout_manager
        self._records = {r["label"]: r for r in lm.get_layout_records(0, "Rigid")}
        self._pens = {k: r for k, r in self._records.items() if r["category"] in PEN_TYPES}
        if len(self._pens) != 4 or "pen_holder" not in self._records:
            raise ValueError("Expected four pens and a pen holder")
        self._bboxes = {
            label: np.asarray(lm.get_instance_bbox_vertices(r["inst_name"], 0), dtype=float)
            for label, r in self._records.items()
        }
        self._pen_checks = {label: self._target_checks(label) for label in self._pens}
        layout = self.seed_manager.get_seed_scene_info(self.env_seeds[0])
        table = layout["Table"]
        self._table_z = float(table["default_pos"][2] + table["scale"][2] / 2)
        self._table_xy = np.asarray(table["default_pos"][:2])
        self._table_half = np.asarray(table["scale"][:2]) / 2
        self.insertion_history = InsertionHistory(
            {k: r["category"] for k, r in self._pens.items()}, int(np.ceil(0.12 / self.dt))
        )
        self._relative_poses = {label: [] for label in self._pens}
        self._holder_hand_poses = {arm: [] for arm in ("left", "right")}
        rm = self.reward_manager
        rm.func_parser.fill_pen_holder_semantic_success = lambda args: float(
            self.insertion_result()["success"]
        )
        rm.check([("fill_pen_holder_semantic_success", {})])
        self._sampling = True

    def sim_step(self, render=True):
        super().sim_step(render=render)
        if self._sampling:
            for label, samples in self._relative_poses.items():
                samples.append(self._relative_pose(label))
                del samples[: -self.insertion_history.stable_ticks]
            for arm, samples in self._holder_hand_poses.items():
                samples.append(self._holder_hand_pose(arm))
                del samples[: -self.insertion_history.stable_ticks]
            arrivals, stable, holder = self._insertion_samples()
            self.insertion_history.update(arrivals, stable, holder["holding_arm"])

    def _pose(self, label):
        p, q = self.scene_manager.layout_manager.get_instance_pose(
            env_idx=0, label=label, relative=False
        )
        return np.asarray(p, dtype=float), np.asarray(q, dtype=float)

    def _object(self, label):
        return self.scene_manager.layout_manager.get_scene_object(
            0, self._records[label]["inst_name"]
        )

    def _relative_pose(self, label):
        bp, bq = self._pose("pen_holder")
        p, q = self._pose(label)
        return np.r_[(p - bp) @ quat2mat(bq), qmult(qinverse(bq), q)].tolist()

    def _holder_hand_pose(self, arm):
        rm = self.robot_manager
        robot = rm.get_robot_by_arm_name(f"{arm}_arm")
        pose = np.asarray(rm.get_real_endpose(robot, is_relative=False)[0])
        tcp = pose[:3] + quat2mat(pose[3:]) @ np.array([0.145, 0, 0])
        p, q = self._pose("pen_holder")
        return np.r_[(p - tcp) @ quat2mat(pose[3:]), qmult(qinverse(pose[3:]), q)].tolist()

    def _hands(self):
        rm = self.robot_manager
        hands = {}
        for arm in ("left", "right"):
            robot = rm.get_robot_by_arm_name(f"{arm}_arm")
            pose = np.asarray(rm.get_real_endpose(robot, is_relative=False)[0])
            tcp = pose[:3] + quat2mat(pose[3:]) @ np.array([0.145, 0, 0])
            opening = np.mean(rm.get_end_effector_real_val(robot, env_idx_list=[0])[0])
            lo, hi = robot.gripper_scale
            hands[arm] = (tcp, float((opening - lo) / (hi - lo)))
        return hands

    def _holder_status(self, hands):
        p, q = self._pose("pen_holder")
        rotation = quat2mat(q)
        bbox = self._bboxes["pen_holder"]
        world = bbox @ rotation.T + p
        bottom = float(world[:, 2].min())
        upright = bool(rotation[2, 2] >= np.cos(np.deg2rad(15)))
        candidates = []
        for arm, (tcp, opening) in hands.items():
            local = (tcp - p) @ rotation
            distance = np.linalg.norm(local - np.clip(local, bbox.min(0), bbox.max(0)))
            if (
                upright
                and bottom >= self._table_z + 0.02
                and distance <= 0.02
                and 0.02 <= local[2] <= 0.10
                and opening < 0.9
                and quiet_relative_poses(
                    self._holder_hand_poses[arm],
                    self._holder_hand_pose(arm),
                    self.insertion_history.stable_ticks,
                )
            ):
                candidates.append(arm)
        obj = self._object("pen_holder")
        slow = bool(
            np.linalg.norm(as_numpy(obj.get_linear_velocity())) <= 0.03
            and np.linalg.norm(as_numpy(obj.get_angular_velocity())) <= 0.5
        )
        on_table = bool(
            abs(bottom - self._table_z) <= 0.008
            and np.all(np.abs(world[:, :2] - self._table_xy) <= self._table_half)
        )
        return {
            "holding_arm": candidates[0] if len(candidates) == 1 else None,
            "upright": upright,
            "on_table": on_table,
            "slow": slow,
            "bottom_z": bottom,
        }

    def _insertion_samples(self):
        hands = self._hands()
        holder = self._holder_status(hands)
        bp, bq = self._pose("pen_holder")
        rotation = quat2mat(bq)
        lower = self._bboxes["pen_holder"].min(0)
        arrivals, stable = set(), set()
        rm = self.reward_manager
        for label in self._pens:
            p, q = self._pose(label)
            pen_rotation = quat2mat(q)
            bbox = self._bboxes[label]
            world = bbox @ pen_rotation.T + p
            local = (world - bp) @ rotation
            # Use the mother's radial/depth checks, and reject objects below
            # the holder floor. The pen need not fit entirely below the rim.
            checks = self._pen_checks[label]
            geometry = bool(
                holder["upright"]
                and rm.check_once(checks[0], 0)
                and rm.check_once(checks[3], 0)
                and local[:, 2].min() >= lower[2] - 0.005
            )
            clear = True
            for arm, (tcp, _) in hands.items():
                if arm == holder["holding_arm"]:
                    continue
                hand_local = (tcp - p) @ pen_rotation
                distance = np.linalg.norm(
                    hand_local - np.clip(hand_local, bbox.min(0), bbox.max(0))
                )
                clear &= distance >= 0.025
            if not geometry or not clear:
                continue
            arrivals.add(label)
            if rm.check_once(checks[1], 0) and quiet_relative_poses(
                self._relative_poses[label],
                self._relative_pose(label),
                self.insertion_history.stable_ticks,
            ):
                stable.add(label)
        return arrivals, stable, holder

    def insertion_result(self):
        result = self.insertion_history.evaluate(self.category_order)
        _, live, holder = self._insertion_samples()
        for category in self.category_order:
            result["category_complete"][category] &= all(
                label in live for label, r in self._pens.items() if r["category"] == category
            )
        result["filled_in_order"] &= all(result["category_complete"].values())
        rm = self.reward_manager
        at_origin = bool(rm.check_once(rm.all_robot_back_to_origin(), 0))
        grippers_open = bool(rm.check_once(rm.is_all_gripper_open(open_threshold=0.8), 0))
        hp, hq = self._pose("pen_holder")
        box = self._bboxes["pen_holder"]
        released = all(
            np.linalg.norm(local - np.clip(local, box.min(0), box.max(0))) >= 0.025
            for local in ((tcp - hp) @ quat2mat(hq) for tcp, _ in self._hands().values())
        )
        returned = (
            holder["upright"]
            and holder["on_table"]
            and holder["slow"]
            and grippers_open
            and released
        )
        result.update(
            holder_status=holder,
            holder_returned=returned,
            at_origin=at_origin,
            grippers_open=grippers_open,
        )
        result["success"] = bool(result["filled_in_order"] and returned and at_origin)
        return result

    def get_task_success(self):
        result = self.insertion_result()
        return {"success": result["success"], "rubric": result}

    def get_task_state(self):
        return {
            "version": 1,
            "history": self.insertion_history.snapshot(),
            "relative_poses": deepcopy(self._relative_poses),
            "holder_hand_poses": deepcopy(self._holder_hand_poses),
        }

    def set_task_state(self, state):
        if state["version"] != 1:
            raise ValueError("Unsupported pen-insertion snapshot version")
        self.insertion_history.restore(deepcopy(state["history"]))
        self._relative_poses = deepcopy(state["relative_poses"])
        self._holder_hand_poses = deepcopy(state["holder_hand_poses"])

    def gen_instruction(self, env_idx):
        return [instruction(self.category_order)]

    def gen_detailed_instruction(self, env_idx):
        return instruction(self.category_order)

    def get_score(self):
        self.reward_manager.score([[("fill_pen_holder_semantic_success", {})]], [100])


def set_object_fixture(env, label, position, orientation):
    """Explicit physical-state fixture; never writes task history or success."""
    obj = env._object(label)
    obj.set_world_pose(position=np.asarray(position), orientation=np.asarray(orientation))
    obj.set_linear_velocity(torch.zeros(3))
    obj.set_angular_velocity(torch.zeros(3))


def settle_fixture(adapter, action, steps=30):
    # Refresh before capturing steps after a discontinuous object-state write.
    # Waiting until the end leaves old-position ghosts in the fixture video.
    refresh_cameras_after_state_change(adapter)
    for _ in range(steps):
        if adapter.env.end_flag[0]:
            break
        adapter.step(action)


def hold_holder_fixture(adapter):
    """Put the holder between the resting right fingers, then physically close.

    This checks holding/insertion predicates, not a collision-free pickup path.
    The holder is not frozen, attached, or repeatedly reset while filling.
    """
    env = adapter.env
    action = adapter.noop_action()
    tcp = env._hands()["right"][0]
    position = tcp - np.array([0, 0, 0.06])
    orientation = np.array([np.sqrt(0.5), 0, 0, np.sqrt(0.5)])
    set_object_fixture(env, "pen_holder", position, orientation)
    action[13] = 0.0
    settle_fixture(adapter, action, 15)
    refresh_cameras_after_state_change(adapter)
    if not env.insertion_history.evaluate(env.category_order)["holder_picked_up"]:
        raise RuntimeError(f"Holder fixture was not physically held: {env.insertion_result()}")
    return action


def place_pen_fixture(adapter, label, action, *, inverted=False, steps=30):
    env = adapter.env
    lm = env.scene_manager.layout_manager
    metadata = lm.get_instance_metadata(inst_name=env._pens[label]["inst_name"], env_idx=0)
    check = np.asarray(metadata["passive"]["functional"]["check"]["frame"][0])
    bp, bq = env._pose("pen_holder")
    q = qmult(bq, qinverse(check[3:]))
    if inverted:
        q = qmult([0, 1, 0, 0], q)
    # Two slim pens toward the front, two broad highlighters toward the back.
    # A/B use identical slots and poses; only the insertion order changes.
    category = env._pens[label]["category"]
    group = sorted(k for k, r in env._pens.items() if r["category"] == category)
    slot = group.index(label)
    offset = np.array([(-1 if slot == 0 else 1) * 0.013, -0.020 if category == "pen" else 0.008, 0])
    if category == "oil_pen":
        q = qmult(bq, qmult([np.sqrt(0.5), 0, 0, np.sqrt(0.5)], qinverse(check[3:])))
        if inverted:
            q = qmult([0, 1, 0, 0], q)
    rotated = env._bboxes[label] @ quat2mat(q).T
    position = bp + quat2mat(bq) @ offset
    position[:2] -= (rotated.min(0) + rotated.max(0))[:2] / 2
    position[2] = bp[2] + 0.009 - rotated[:, 2].min()
    set_object_fixture(env, label, position, q)
    settle_fixture(adapter, action, steps)
    if steps:
        refresh_cameras_after_state_change(adapter)


def return_holder_fixture(adapter, target_pose, action):
    env = adapter.env
    bp, bq = env._pose("pen_holder")
    target_p, target_q = target_pose
    rotation = quat2mat(target_q) @ quat2mat(bq).T
    for label in ("pen_holder", *sorted(env._insertion_samples()[0])):
        p, q = env._pose(label)
        set_object_fixture(
            env, label, target_p + rotation @ (p - bp), qmult(qmult(target_q, qinverse(bq)), q)
        )
    action = action.copy()
    action[[6, 13]] = 1.0
    settle_fixture(adapter, action, 40)
    refresh_cameras_after_state_change(adapter)
    return action


def solve(adapter, entry):
    """State fixture permitted by tasks.md; no fabricated insertion/holding events."""
    env = adapter.env
    initial_holder = env._pose("pen_holder")
    action = hold_holder_fixture(adapter)
    for category in env.category_order:
        for label in sorted(k for k, r in env._pens.items() if r["category"] == category):
            place_pen_fixture(adapter, label, action)
    return_holder_fixture(adapter, initial_holder, action)
    if not adapter.check_success(entry)["success"]:
        raise RuntimeError(f"Pen-holder fixture failed: {env.insertion_result()}")
