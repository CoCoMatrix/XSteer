"""ManiSkill3 single-arm adapter.

One entry builds the scene registered under ``entry.task`` (tasks/scene_env.py) and scores the
condition named by ``entry.task_kwargs["condition"]``. The robot is the Panda with a wrist
camera, controlled by absolute joint position targets (``pd_joint_pos``: 7 arm joints and one
gripper value), the control mode of the official ManiSkill3 motion-planning demonstrations.
Physics runs on the CPU (PhysX), which is deterministic for a given seed.
"""

from __future__ import annotations

import os
from copy import deepcopy
from typing import Any

os.environ.setdefault("VK_ICD_FILENAMES", "/usr/share/vulkan/icd.d/nvidia_icd.json")

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import sapien  # noqa: E402
import torch  # noqa: E402

from xsteer.platform import (  # noqa: E402
    Capabilities,
    PlatformAdapter,
    PrivilegedState,
    ResetObject,
    workspace_supported,
)
from xsteer.schema.annotation import CameraModel  # noqa: E402

from . import tasks  # noqa: E402, F401  (importing registers the scenes with ManiSkill)
from .predicates import PREDICATES  # noqa: E402
from .tasks.monitor import Monitor  # noqa: E402
from .tasks.scene_env import IMAGE, ROBOT  # noqa: E402

CAMERAS = {"front": "base_camera", "wrist": "hand_camera"}
MAIN_CAMERA = "front"
CONTROL_MODE = "pd_joint_pos"
SETTLE_STEPS = 10  # control steps holding still after reset so dropped objects come to rest
WORKSPACE_XY = ((-0.35, 0.35), (-0.40, 0.40))
GRIPPER_OPEN = 0.04  # m, finger joint position of the open Panda gripper


def _np(x) -> np.ndarray:
    if torch.is_tensor(x):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=np.float64)


def _rgb(image) -> np.ndarray:
    array = _np(image) if torch.is_tensor(image) else np.asarray(image)
    return np.ascontiguousarray(array.reshape(array.shape[-3:])[..., :3]).astype(np.uint8)


class ManiSkill3Adapter(PlatformAdapter):
    name = "maniskill3"
    capabilities = Capabilities(
        object_gt="gt",
        has_expert=True,
        arms=["main"],
        cameras=list(CAMERAS),
    )

    def __init__(self) -> None:
        self.env = None
        self._task: str | None = None
        self.monitor: Monitor | None = None
        self._last_action: np.ndarray | None = None
        self._obs = None
        self.entry = None
        self._roots: dict[str, np.ndarray] = {}  # fixed articulation roots, see get_state

    # ------------------------------------------------------------------ build
    def _build(self, task: str) -> None:
        if self._task == task:
            return
        self.close()
        self.env = gym.make(
            task,
            num_envs=1,
            obs_mode="rgb",
            control_mode=CONTROL_MODE,
            sim_backend="physx_cpu",
            render_backend="gpu",
            robot_uids=ROBOT,
            sensor_configs={"width": IMAGE, "height": IMAGE},
            reconfiguration_freq=0,
        )
        self._task = task
        self.monitor = None

    @property
    def base(self):
        return self.env.unwrapped

    def close(self) -> None:
        if self.env is not None:
            self.env.close()
        self.env, self._task, self.monitor = None, None, None

    @property
    def scene(self):
        return self.base.SCENE

    def condition(self, entry):
        return self.scene.conditions[entry.task_kwargs["condition"]]

    # ------------------------------------------------------------------ episode
    def reset(self, entry, seed):
        self._build(entry.task)
        self.entry = entry
        self._obs, _ = self.env.reset(seed=int(seed))
        self._last_action = self._hold_action()
        for _ in range(SETTLE_STEPS):
            self._obs = self.env.step(self._torch(self._last_action))[0]
        self._snap_objects()
        if self.monitor is None:
            self.monitor = Monitor(self.base)
        self.monitor.reset()
        return self._policy_obs()

    def _snap_objects(self) -> None:
        """Round the settled object poses and stop them.

        PhysX keeps contact data from the previous episode, so the same seed can settle a YCB
        mesh 1e-7 m differently; rounding to 0.1 mm and 1e-4 in the quaternion makes every
        reset with one seed give the same state.
        """
        for actor in self.base.objs.values():
            if actor.px_body_type != "dynamic":
                continue
            p = np.round(_np(actor.pose.p).reshape(3), 4)
            q = _np(actor.pose.q).reshape(4)
            q = np.round(q / np.linalg.norm(q), 4)
            actor.set_pose(sapien.Pose(p=p.tolist(), q=(q / np.linalg.norm(q)).tolist()))
            actor.set_linear_velocity(torch.zeros(3))
            actor.set_angular_velocity(torch.zeros(3))
        self._obs = self.base.get_obs()

    def _hold_action(self) -> np.ndarray:
        """Hold the current arm joints with the gripper open."""
        qpos = _np(self.base.agent.robot.get_qpos()).reshape(-1)
        return np.r_[qpos[:7], 1.0].astype(np.float32)

    def _torch(self, action: np.ndarray):
        return torch.as_tensor(action, dtype=torch.float32).reshape(1, -1)

    def step(self, action):
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        self._obs = self.env.step(self._torch(action))[0]
        self._last_action = action.copy()
        self.monitor.update()
        return self._policy_obs()

    def noop_action(self):
        return self._last_action.copy()

    @property
    def success_window_steps(self):
        return 0

    def _policy_obs(self) -> dict[str, Any]:
        sensors = self._obs["sensor_data"]
        out = {f"{cam}_rgb": _rgb(sensors[uid]["rgb"]) for cam, uid in CAMERAS.items()}
        agent = self._obs["agent"]
        out["robot.qpos"] = _np(agent["qpos"]).reshape(-1).astype(np.float32)
        out["robot.qvel"] = _np(agent["qvel"]).reshape(-1).astype(np.float32)
        out["robot.tcp_pose"] = _np(self._obs["extra"]["tcp_pose"]).reshape(-1).astype(np.float32)
        out["instruction"] = self.condition(self.entry).instruction
        return out

    def frame(self):
        return _rgb(self._obs["sensor_data"][CAMERAS[MAIN_CAMERA]]["rgb"])

    # ------------------------------------------------------------------ scoring
    def check_success(self, entry):
        if entry.success_predicate is not None:
            success = PREDICATES[entry.success_predicate](self.privileged_state(), entry)
            return {"success": bool(success), "rubric": {}}
        rubric = self.monitor.rubric(self.condition(entry))
        return {"success": all(rubric.values()), "rubric": rubric}

    # ------------------------------------------------------------------ state
    def get_state(self):
        sim = {k: _tree_np(v) for k, v in self.base.get_state_dict().items()}
        # The Panda base is fixed, yet PhysX reads its root pose back after set_state_dict
        # with a 1e-8 wobble in y and z that never settles; the root (pose and velocity) carries
        # no information, so the snapshot always records the first one read.
        arts = sim.get("articulations", {})
        for name, value in arts.items():
            root = self._roots.setdefault(name, np.array(value[..., :13], copy=True))
            value[..., :13] = root
        return {
            "task": self._task,
            "sim": sim,
            "shift": _np(self.base.shift),
            "monitor": self.monitor.get(),
            "last_action": self._last_action.copy(),
        }

    def set_state(self, state):
        if state["task"] != self._task:
            raise ValueError("cannot restore a snapshot from another scene")
        state = deepcopy(state)
        self.base.set_state_dict(_tree_torch(state["sim"]))
        self.base.shift = torch.as_tensor(state["shift"], dtype=torch.float32)
        self.monitor.set(state["monitor"])
        self._last_action = state["last_action"]
        # The controller targets follow the restored joints, as after a reset.
        self.base.agent.controller.reset()
        self._obs = self.base.get_obs()

    def state_for_comparison(self, state):
        return state

    # ------------------------------------------------------------------ ground truth
    def privileged_state(self) -> PrivilegedState:
        agent = self.base.agent
        tcp = _np(agent.tcp.pose.raw_pose).reshape(7)  # xyz + wxyz
        fingers = _np(agent.robot.get_qpos()).reshape(-1)[7:9]
        opening = float(np.clip(np.mean(fingers) / GRIPPER_OPEN, 0.0, 1.0))
        objects = {
            name: _np(actor.pose.raw_pose).reshape(7) for name, actor in self.base.objs.items()
        }
        return PrivilegedState(
            t=self.monitor.t,
            ee_pose={"main": tcp},
            gripper={"main": opening},
            cameras=self._cameras(),
            object_pose=objects,
            extras={
                "held": list(self.monitor.held),
                "events": dict(self.monitor.first),
                "markers": {
                    m.name: self.base.marker_xyz(m.name).tolist() for m in self.scene.markers
                },
            },
        )

    def _cameras(self) -> dict[str, CameraModel]:
        params = self.base.get_sensor_params()
        cams = {}
        for name, uid in CAMERAS.items():
            p = params[uid]
            K = _np(p["intrinsic_cv"]).reshape(3, 3)
            T_cam_world = np.eye(4)
            T_cam_world[:3, :] = _np(p["extrinsic_cv"]).reshape(3, 4)
            cams[name] = CameraModel(
                name=name, width=IMAGE, height=IMAGE, K=K, T_world_cam=np.linalg.inv(T_cam_world)
            )
        return cams

    def reset_objects(self):
        scene = self.scene
        supports = {"table"} | {o.name for o in scene.objects if o.fixed}
        supports |= {w.name for w in scene.walls}
        movable = [o.name for o in scene.objects if not o.fixed]
        sim = self.base.scene
        table = self.base.table_scene.table
        others = {**self.base.objs, **self.base.walls}
        pairs = []
        for name in movable:
            actor = self.base.objs[name]
            if self.monitor._touching(actor, table):
                pairs.append((name, "table"))
            for other, b in others.items():
                if (
                    other != name
                    and float(np.linalg.norm(_np(sim.get_pairwise_contact_forces(actor, b)))) > 1e-3
                ):
                    pairs.append((name, other))
        supported = workspace_supported(pairs, supports)
        result = {}
        for name in movable:
            actor = self.base.objs[name]
            result[name] = ResetObject(
                supported=name in supported,
                linear_speed=float(np.linalg.norm(_np(actor.linear_velocity))),
                angular_speed=float(np.linalg.norm(_np(actor.angular_velocity))),
            )
        return result

    def reset_issues(self):
        issues = []
        (x0, x1), (y0, y1) = WORKSPACE_XY
        for name, actor in self.base.objs.items():
            x, y, _ = _np(actor.pose.p).reshape(3)
            if not (x0 <= x <= x1 and y0 <= y <= y1):
                issues.append(f"{name} is outside the workspace ({x:.2f}, {y:.2f})")
        if self.monitor.held:
            issues.append(f"the gripper touches {', '.join(self.monitor.held)} after reset")
        # Footprints of objects, bins and walls must not overlap.
        names = list(self.base.objs) + list(self.base.walls)
        boxes = {n: self.monitor.aabb(n) for n in names}
        for i, a in enumerate(names):
            for b in names[i + 1 :]:
                (alo, ahi), (blo, bhi) = boxes[a], boxes[b]
                dx = min(ahi[0], bhi[0]) - max(alo[0], blo[0])
                dy = min(ahi[1], bhi[1]) - max(alo[1], blo[1])
                if dx > 0.002 and dy > 0.002:
                    issues.append(f"{a} and {b} overlap ({dx:.3f} x {dy:.3f} m)")
        return issues


def _tree_np(value):
    if isinstance(value, dict):
        return {k: _tree_np(v) for k, v in value.items()}
    return _np(value)


def _tree_torch(value):
    if isinstance(value, dict):
        return {k: _tree_torch(v) for k, v in value.items()}
    return torch.as_tensor(value, dtype=torch.float32)
