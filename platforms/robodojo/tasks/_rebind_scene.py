"""Isaac-side helpers shared by the Rebind tasks: poses, fixtures, history plumbing."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from transforms3d.quaternions import mat2quat, quat2mat

from platforms.robodojo.snapshot import refresh_cameras_after_state_change
from platforms.robodojo.tasks._rebind_order import MilestoneHistory

LAYOUTS = Path(__file__).resolve().parents[1] / "env/layouts"


class RebindMixin:
    """Single-env history sampling around a native RoboDojo mother task.

    Subclasses implement ``_milestones()`` (set of active names), ``_rubric()``
    and ``gen_instruction``. The mixin registers one success predicate with the
    native RewardManager so native eval and XSteer read the same judgement.
    """

    rebuild_on_reset = True
    layout_dir = None  # subclasses: directory name under env/layouts, or None for native seeds
    mother_task = None  # native mother task name; its eval layouts are used when layout_dir is None

    def _rebind_init(self):
        self._sampling = False
        if self.num_envs != 1:
            raise NotImplementedError("Rebind tasks require one environment")

    def configure_evaluation(self):
        """Pinned task layouts when declared; otherwise the mother's own eval layouts.

        The native SeedManager globs ``<task_name>_<n>.json``; a subclass task name has no
        files of its own, so seed n maps to the mother's ``<mother>_<n>.json`` (the same
        seeds as the Standard mother task).
        """
        if self.eval_seed != 0:
            raise ValueError(f"{type(self).__name__} supports layout_set 0")
        manager = self.seed_manager
        if self.layout_dir is None:
            from env.global_configs import ASSETS_PATH, BENCHMARK

            mother = self.mother_task
            directory = Path(ASSETS_PATH, "Eval_Layout", BENCHMARK, manager.config_name, "0")
            files = {}
            for path in directory.glob(f"{mother}_*.json"):
                stem, _, index = path.stem.rpartition("_")
                if stem == mother and index.isdigit():
                    files[int(index)] = path
        else:
            directory = LAYOUTS / self.layout_dir
            files = {int(path.stem): path for path in directory.glob("*.json")}
        if not files:
            raise FileNotFoundError(directory)
        manager.seed_info = {k: {"scene_layout": str(v)} for k, v in sorted(files.items())}
        manager.seed_list = sorted(manager.seed_info)
        manager.st_idx, manager.ed_idx, manager.idx = 0, len(files), 0

    def reset(self, seed=None, options=None):
        self._sampling = False
        super().reset(seed=seed, options=options)

    # -- scene access -------------------------------------------------------------
    def _load_records(self):
        lm = self.scene_manager.layout_manager
        self._records = {
            r["label"]: r
            for kind in ("Rigid", "Geometry", "Articulation")
            for r in lm.get_layout_records(0, kind)
        }

    def _pose(self, label):
        p, q = self.scene_manager.layout_manager.get_instance_pose(0, label=label, relative=False)
        return np.array(p, dtype=float, copy=True), np.array(q, dtype=float, copy=True)

    def _object(self, label):
        return self.scene_manager.layout_manager.get_scene_object(
            0, self._records[label]["inst_name"]
        )

    def _functional(self, label, tag, kind="passive"):
        lm = self.scene_manager.layout_manager
        inst = self._records[label]["inst_name"]
        return np.asarray(
            lm.get_functional_points(
                tag=tag,
                type=kind,
                config=lm.get_instance_metadata(0, inst_name=inst),
                ret="list",
                obj_name=inst,
                env_idx=0,
            ),
            dtype=float,
        )

    def _ok(self, check):
        return bool(self.reward_manager.check_once(check, 0))

    def _all(self, checks):
        return all(self._ok(c) for c in checks)

    # -- history ------------------------------------------------------------------
    def _start_history(self):
        self.history = MilestoneHistory()
        rm = self.reward_manager
        name = f"{type(self).__name__}_success"
        setattr(rm.func_parser, name, lambda args: float(self.get_task_success()["success"]))
        rm.check([(name, {})])
        self._success_name = name
        self._sampling = True

    def sim_step(self, render=True):
        super().sim_step(render=render)
        if self._sampling:
            self.history.update(self._milestones())

    def get_task_success(self):
        result = self._judge()
        result["rubric"]["milestones"] = sorted(self.history.first)
        return result

    def _home_and_open(self):
        rm = self.reward_manager
        return {
            "arms_home": self._ok(rm.all_robot_back_to_origin()),
            "grippers_open": self._ok(rm.is_all_gripper_open(open_threshold=0.8)),
        }

    def get_task_state(self):
        return {
            "version": 1,
            "history": self.history.snapshot(),
            "extra": deepcopy(self._extra_state()),
        }

    def set_task_state(self, state):
        if state["version"] != 1:
            raise ValueError("Unsupported rebind history")
        self.history.restore(state["history"])
        self._restore_extra_state(deepcopy(state["extra"]))

    def _extra_state(self):
        return {}

    def _restore_extra_state(self, state):
        pass

    def gen_detailed_instruction(self, env_idx):
        return self.gen_instruction(env_idx)[0]

    def get_score(self):
        self.reward_manager.score([[(self._success_name, {})]], [100])


def set_pose(env, label, p, q):
    obj = env._object(label)
    obj.set_world_pose(position=np.asarray(p, dtype=float), orientation=np.asarray(q, dtype=float))
    if hasattr(obj, "set_linear_velocity"):
        obj.set_linear_velocity(torch.zeros(3))
        obj.set_angular_velocity(torch.zeros(3))


def settle(adapter, seconds=0.5):
    """Advance physics with history sampling; this is a state fixture, not a policy."""
    refresh_cameras_after_state_change(adapter)
    env = adapter.env
    for _ in range(max(1, int(np.ceil(seconds / env.dt)))):
        env.sim_step(render=True)
    env.reward_manager.step()
    refresh_cameras_after_state_change(adapter)


def set_joint_ratio(env, label, tag, ratio):
    """Drive the joint(s) behind a passive functional tag to a fraction of their range."""
    lm = env.scene_manager.layout_manager
    inst_name = env._records[label]["inst_name"]
    meta = lm.get_instance_metadata(0, inst_name=inst_name)
    joints = meta["passive"]["functional"][tag].get("parent_joint", [])
    joints = [joints] if isinstance(joints, str) else list(joints)
    inst = env._object(label)
    positions = np.asarray(inst.get_current_joint_positions(), dtype=float).reshape(-1)
    names = list(inst.dof_names)
    for joint in joints:
        info = inst.get_joint_info(joint)
        positions[names.index(joint)] = info["lower"] + ratio * (info["upper"] - info["lower"])
    inst.set_current_joint_positions(positions)
    if hasattr(inst, "set_joint_position_targets"):
        try:
            inst.set_joint_position_targets(torch.tensor(positions, dtype=torch.float32))
        except Exception:  # noqa: BLE001 - targets are optional on undriven joints
            pass


def frame(values):
    """[x, y, z, qw, qx, qy, qz] -> 4x4 homogeneous transform."""
    t = np.eye(4)
    t[:3, :3] = quat2mat(np.asarray(values[3:7], dtype=float))
    t[:3, 3] = np.asarray(values[:3], dtype=float)
    return t


def pose_frame(env, label):
    p, q = env._pose(label)
    return frame([*p, *q])


def set_frame(env, label, t):
    set_pose(env, label, t[:3, 3], mat2quat(t[:3, :3]))


def rot_z(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
