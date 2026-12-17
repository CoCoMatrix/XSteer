"""Ordered semantic sorting; import only after Isaac Sim AppLauncher starts."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from task.RoboDojo.tasks.classify_objects import classify_objects
from transforms3d.quaternions import qmult, quat2mat

from platforms.robodojo.snapshot import refresh_cameras_after_state_change
from platforms.robodojo.tasks._sorting_order import (
    CATEGORIES,
    PlacementHistory,
    instruction,
    validate_order,
)


class classify_objects_semantic(classify_objects):
    """Mother task: classify_objects.
    Change: semantic references select the required category placement order.
    Success: released, settled sorting in order, separate baskets, arms at origin.
    """

    # Native soft reset fails its own stability check on repeated resets of
    # these layouts. Rebuild the scene instead of weakening that check.
    rebuild_on_reset = True

    def __init__(self, config, app, *, category_order=CATEGORIES, **kwargs):
        self.category_order = validate_order(category_order)
        self.placement_history = None
        self._sampling = False
        super().__init__(config, app, **kwargs)
        if self.num_envs != 1:
            raise NotImplementedError("Ordered sorting currently supports one environment")

    def configure_evaluation(self):
        """Pin seed-to-layout mapping without modifying the shared asset directory."""
        if self.eval_seed != 0:
            raise ValueError("classify_objects_semantic currently has layout_set 0 only")
        directory = Path(__file__).resolve().parents[1] / "env/layouts/classify_objects_semantic"
        files = sorted(directory.glob("*.json"), key=lambda p: int(p.stem))
        if not files:
            raise FileNotFoundError(f"No pinned layouts in {directory}")
        manager = self.seed_manager
        manager.seed_info = {int(p.stem): {"scene_layout": str(p)} for p in files}
        manager.seed_list = sorted(manager.seed_info)
        manager.st_idx, manager.ed_idx = 0, len(files)
        manager.idx = 0

    def reset(self, seed=None, options=None):
        self._sampling = False
        self.placement_history = None
        super().reset(seed=seed, options=options)

    def run_reward(self):
        lm = self.scene_manager.layout_manager
        self._records = {r["label"]: r for r in lm.get_layout_records(0, "Rigid")}
        categories = {label: record["category"] for label, record in self._records.items()}
        self.placement_history = PlacementHistory(categories, int(np.ceil(0.12 / self.dt)))
        self._bboxes = {}
        for typ in ("Rigid", "Geometry"):
            for record in lm.get_layout_records(0, typ):
                label = record.get("label")
                if label in self._records or label in self._basket_labels():
                    self._bboxes[label] = np.asarray(
                        lm.get_instance_bbox_vertices(record["inst_name"], 0), dtype=float
                    ).reshape(-1, 3)
        # A task-local native predicate: official evaluator and adapter share it.
        self.reward_manager.func_parser.classify_objects_semantic_success = lambda args: float(
            self.sorting_result()["success"]
        )
        self.reward_manager.check([("classify_objects_semantic_success", {})])
        self._sampling = True

    def sim_step(self, render=True):
        super().sim_step(render=render)
        if self._sampling:
            placements, arrivals = self._placement_samples()
            self.placement_history.update(placements, arrivals)

    def _pose(self, label):
        p, q = self.scene_manager.layout_manager.get_instance_pose(
            env_idx=0, label=label, relative=False
        )
        return np.asarray(p, dtype=float), np.asarray(q, dtype=float)

    def _valid_placements(self):
        return self._placement_samples()[0]

    def _placement_samples(self):
        """Full bounding-box containment, low velocity and gripper clearance.

        Limits are fixed for the task: 3 mm inset at the rim, 5 mm vertical
        tolerance, speed <= 3 cm/s, angular speed <= 0.5 rad/s, 3 cm TCP
        clearance from the object box, sustained for 0.12 simulated seconds.
        This is conservative geometric release evidence, not a contact sensor.
        """
        lm, rm = self.scene_manager.layout_manager, self.robot_manager
        tcp_positions = []
        for robot in rm.robot_list:
            pose = np.asarray(rm.get_real_endpose(robot, is_relative=False)[0])
            tcp_positions.append(pose[:3] + quat2mat(pose[3:]) @ np.array([0.145, 0, 0]))
        baskets = {b: self._pose(b) for b in self._basket_labels()}
        placed, arrivals = {}, {}
        for label, record in self._records.items():
            obj = lm.get_scene_object(0, record["inst_name"])
            slow = np.linalg.norm(obj.get_linear_velocity()) <= 0.03 and (
                np.linalg.norm(obj.get_angular_velocity()) <= 0.5
            )
            p, q = self._pose(label)
            rotation = quat2mat(q)
            bbox = self._bboxes[label]
            # Distance of the TCP from the object's oriented bounding box.
            near = False
            for tcp in tcp_positions:
                local = (tcp - p) @ rotation
                closest = np.clip(local, bbox.min(0), bbox.max(0))
                near |= np.linalg.norm(local - closest) < 0.03
            if near:
                continue
            world = bbox @ rotation.T + p
            for basket, (bp, bq) in baskets.items():
                local = (world - bp) @ quat2mat(bq)
                lower, upper = self._bboxes[basket].min(0), self._bboxes[basket].max(0)
                if (
                    np.all(local[:, :2] >= lower[:2] + 0.003)
                    and np.all(local[:, :2] <= upper[:2] - 0.003)
                    and local[:, 2].min() >= lower[2] - 0.005
                    and local[:, 2].max() <= upper[2] + 0.005
                ):
                    arrivals[label] = basket
                    if slow:
                        placed[label] = basket
        return placed, arrivals

    def sorting_result(self):
        result = self.placement_history.evaluate(self.category_order)
        live = self._valid_placements()
        for category in self.category_order:
            assigned = result["category_to_basket"].get(category)
            result["category_complete"][category] &= assigned is not None and all(
                live.get(label) == assigned
                for label, record in self._records.items()
                if record["category"] == category
            )
        result["sorted_in_order"] = result["order_valid"] and all(
            result["category_complete"].values()
        )
        rm = self.reward_manager
        at_origin = bool(rm.check_once(rm.all_robot_back_to_origin(), 0))
        grippers_open = bool(rm.check_once(rm.is_all_gripper_open(open_threshold=0.8), 0))
        result.update(at_origin=at_origin, grippers_open=grippers_open)
        result["success"] = result["sorted_in_order"] and at_origin and grippers_open
        return result

    def get_task_state(self):
        return {"version": 1, "history": self.placement_history.snapshot()}

    def get_task_success(self):
        result = self.sorting_result()
        return {"success": bool(result["success"]), "rubric": result}

    def set_task_state(self, state):
        if state["version"] != 1:
            raise ValueError("Unsupported ordered-sorting snapshot version")
        self.placement_history.restore(state["history"])
        # Keep the current reset's category_order. No goal-specific success latch
        # or phase is copied from the source entry.

    def gen_instruction(self, env_idx):
        return [instruction(self.category_order)]

    def gen_detailed_instruction(self, env_idx):
        return instruction(self.category_order)

    def get_score(self):
        # No inherited unordered partial score that could contradict the task.
        self.reward_manager.score([[("classify_objects_semantic_success", {})]], [100])


def place_fixture(adapter, label, basket, slot, count, settle_steps=45):
    """Move one object above a basket, then let real gravity settle it.

    This is an explicit predicate fixture, not a robot pick-and-place expert.
    No event or success flag is injected. All events arise during adapter.step.
    """
    env = adapter.env
    lm = env.scene_manager.layout_manager
    record = env._records[label]
    obj = lm.get_scene_object(0, record["inst_name"])
    bbox = env._bboxes[label]
    bp, bq = env._pose(basket)
    # The long axis of a pen lies along X in this fixture. Other objects use
    # their native upright orientation. Spread objects without overlap.
    category = record["category"]
    metadata = lm.get_instance_metadata(inst_name=record["inst_name"], env_idx=0)
    tag = "side" if category == "pen" else "up"
    q = np.asarray(metadata["active"]["place"][tag]["orientation"], dtype=float)
    q /= np.linalg.norm(q)
    dims = np.ptp(bbox @ quat2mat(q).T, axis=0)
    if category == "toy_car" and dims[0] > dims[1]:
        q = qmult([np.sqrt(0.5), 0, 0, np.sqrt(0.5)], q)
    rotated = bbox @ quat2mat(q).T
    offset = np.zeros(3)
    if category == "pen":
        offset[1] = (slot - (count - 1) / 2) * 0.056
    else:
        offset[0] = (slot - (count - 1) / 2) * 0.067
    center_xy = (rotated.min(0) + rotated.max(0))[:2] / 2
    position = bp + quat2mat(bq) @ offset
    position[:2] -= center_xy
    floor_z = bp[2] + env._bboxes[basket][:, 2].min()
    position[2] = floor_z + 0.015 - rotated[:, 2].min()
    obj.set_world_pose(position=position, orientation=q)
    obj.set_linear_velocity(torch.zeros(3))
    obj.set_angular_velocity(torch.zeros(3))
    if settle_steps:
        refresh_cameras_after_state_change(adapter)
    for _ in range(settle_steps):
        if env.end_flag[0]:
            break
        adapter.step(adapter.noop_action())
    if settle_steps:
        refresh_cameras_after_state_change(adapter)
    return deepcopy(env.sorting_result())


def solve(adapter, entry):
    """Predicate feasibility fixture allowed by docs/specs/tasks.md §2.

    It does not demonstrate robot grasping or collision-free arm trajectories.
    """
    env = adapter.env
    mapping = {"pen": "basket0", "action_camera": "basket1", "toy_car": "basket2"}
    for category in env.category_order:
        labels = sorted(label for label, r in env._records.items() if r["category"] == category)
        for slot, label in enumerate(labels):
            place_fixture(adapter, label, mapping[category], slot, len(labels), settle_steps=0)
        refresh_cameras_after_state_change(adapter)
        # Same-category objects may arrive together; later categories only
        # arrive after the whole current category has physically settled.
        for _ in range(45):
            if env.end_flag[0]:
                break
            adapter.step(adapter.noop_action())
        refresh_cameras_after_state_change(adapter)
    if not adapter.check_success(entry)["success"]:
        raise RuntimeError(f"Sorting fixture did not settle successfully: {env.sorting_result()}")
