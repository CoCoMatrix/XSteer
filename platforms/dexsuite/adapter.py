"""DexSuite (Genesis) single-arm adapter.

One entry builds the scene registered under ``entry.task`` with the gripper named in
``entry.task_kwargs["gripper"]``; ``task_kwargs["condition"]`` selects which condition of the
scene is scored. The arm uses DexSuite's ``osc_pose_abs_quat`` controller and the hand its
normalised joint-position controller, the setup the DexSuite datasets were recorded with.
"""

from __future__ import annotations

import os
from copy import deepcopy
from typing import Any

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("PYGLET_HEADLESS", "1")

import dexsuite as ds  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from xsteer.platform import (  # noqa: E402
    Capabilities,
    PlatformAdapter,
    PrivilegedState,
    ResetObject,
    workspace_supported,
)
from xsteer.schema.annotation import CameraModel  # noqa: E402

from . import tasks  # noqa: E402, F401  (importing registers the scenes with DexSuite)
from .predicates import PREDICATES  # noqa: E402
from .tasks.monitor import Monitor  # noqa: E402

CAMERAS = ["front", "wrist"]
MAIN_CAMERA = "front"
SETTLE_STEPS = 20  # control steps run after reset so dropped objects come to rest
DAMP_EVERY = 5  # zero object velocities this often while settling: round fruit and balls rock
ARM_CONFIG = {
    "normalized": False,
    "clip": False,
    "lin_range": [1.5, 1.0, 1.0],
    "mink_substeps": 12,
    "position_cost": 8.0,
    "orientation_cost": 6.0,
    "posture_cost": 0.02,
    "damping_cost": 0.004,
    "max_joint_step": 0.05,
    "pos_tol": 0.001,
    "rot_tol": 0.001,
}
WORKSPACE_XY = ((0.10, 0.75), (-0.55, 0.55))
GL_TO_CV = np.diag([1.0, -1.0, -1.0, 1.0])


def _np(x) -> np.ndarray:
    return x.detach().cpu().numpy().astype(np.float64)


def _rgb(image) -> np.ndarray:
    array = image.detach().cpu().numpy() if torch.is_tensor(image) else np.asarray(image)
    return np.ascontiguousarray(array[..., :3]).astype(np.uint8)


class DexSuiteAdapter(PlatformAdapter):
    name = "dexsuite"
    capabilities = Capabilities(object_gt="gt", has_expert=True, arms=["main"], cameras=CAMERAS)

    def __init__(self) -> None:
        ds.set_device("cuda" if torch.cuda.is_available() else "cpu")
        self.env = None
        self._key = None
        self.monitor: Monitor | None = None
        self._last_action: np.ndarray | None = None
        self._obs = None
        self._reset_cache: dict = {}  # (task, gripper, seed) -> settled snapshot, see reset

    # ------------------------------------------------------------------ build
    def _build(self, task: str, gripper: str) -> None:
        if self._key == (task, gripper):
            return
        self.close()
        self.env = ds.make(
            task,
            robot=ds.options.RobotOptions(
                type_of_robot="single",
                visualize_tcp=False,
                single=ds.options.ArmOptions(
                    manipulator="franka",
                    gripper=gripper,
                    manipulator_controller=ds.options.ControllerOptions(
                        name="osc_pose_abs_quat", config=ARM_CONFIG
                    ),
                    gripper_controller=ds.options.ControllerOptions(
                        name="joint_position", config={"normalized": True, "clip": False}
                    ),
                ),
            ),
            cameras=CAMERAS,
            render_mode=None,
        )
        self._key = (task, gripper)
        robot = self.env.robot
        self._robot_links = {
            link.idx for ent in (robot.arm_ent, robot.hand_ent) for link in ent.links
        }
        self._link_owner: dict[int, str] = {}
        for name, ent in self.env.entities.items():
            for link in ent.links:
                self._link_owner[link.idx] = name
        for name, ent in getattr(self.env, "_mat_collider", {}).items():
            for link in ent.links:
                self._link_owner[link.idx] = name
        scene_ents = {id(e) for e in self.env.entities.values()}
        scene_ents |= {id(e) for e in getattr(self.env, "_mat_collider", {}).values()}
        scene_ents |= {id(e) for e in getattr(self.env, "_markers", {}).values()}
        for ent in self.env.scene.entities:
            if id(ent) in scene_ents or ent in (robot.arm_ent, robot.hand_ent):
                continue
            for link in ent.links:
                self._link_owner[link.idx] = "table"  # arena: floor plane, table, robot mount
        self.monitor = Monitor(self.env, self._robot_links, self._link_owner)

    def close(self) -> None:
        if self.env is not None:
            self.env.close()
        self.env, self._key, self.monitor = None, None, None

    @property
    def scene(self):
        return self.env.SCENE

    def condition(self, entry):
        return self.scene.conditions[entry.task_kwargs["condition"]]

    # ------------------------------------------------------------------ episode
    def reset(self, entry, seed):
        self._build(entry.task, entry.task_kwargs["gripper"])
        self.entry = entry
        self._obs, _ = self.env.reset(seed=seed)
        self._origin_tcp = _np(self._obs["state"]["gripper"]["tcp_pos"]).reshape(3)
        self._last_action = self._hold_action()
        for i in range(SETTLE_STEPS):
            self.env.step(torch.as_tensor(self._last_action))
            if (i + 1) % DAMP_EVERY == 0 and i + 1 < SETTLE_STEPS:
                for obj in self.scene.objects:
                    if not obj.fixed:
                        ent = self.env.entities[obj.name]
                        ent.set_dofs_velocity(torch.zeros(ent.n_dofs, device=self.env.device))
        # Speeds after the last undamped steps: what the reset check sees.
        self._settle_speeds = {
            obj.name: (
                float(np.linalg.norm(_np(self.env.entities[obj.name].get_vel()))),
                float(np.linalg.norm(_np(self.env.entities[obj.name].get_ang()))),
            )
            for obj in self.scene.objects
            if not obj.fixed
        }
        self._canonicalize(seed)
        self.monitor.reset()
        return self._policy_obs()

    def _canonicalize(self, seed: int) -> None:
        """Make the settled reset state a function of the seed alone.

        GPU contact solving is not bitwise deterministic: two resets with one seed differ by
        about 1e-8 m after settling. The first reset of a (scene, hand, seed) rounds poses to
        1e-5 and zeroes the (already near-zero) velocities; later resets restore that snapshot,
        so they are bit-identical in a process and agree to 1e-5 m across processes.
        """
        key = (*self._key, seed)
        if key not in self._reset_cache:
            state = self.get_state()
            state["physics"] = [
                (np.round(q.astype(np.float64), 5), np.zeros_like(v)) for q, v in state["physics"]
            ]
            self._reset_cache[key] = (state, self._settle_speeds)
        state, self._settle_speeds = self._reset_cache[key]
        self.set_state(state)

    def _hold_action(self) -> np.ndarray:
        """Zero offset from the reset wrist pose, identity rotation, hand at its home pose."""
        hand = self.env.robot.hand_ctrl
        lo, hi = _np(hand._lo_1d), _np(hand._hi_1d)
        home = _np(hand.home_q).reshape(-1)
        grip = np.clip(2.0 * (home - lo) / np.maximum(hi - lo, 1e-9) - 1.0, -1.0, 1.0)
        return np.concatenate([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], grip]).astype(np.float32)

    def step(self, action):
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        self._obs = self.env.step(torch.as_tensor(action))[0]
        self._last_action = action.copy()
        self.monitor.update()
        return self._policy_obs()

    def noop_action(self):
        return self._last_action.copy()

    @property
    def success_window_steps(self):
        return 0

    def _policy_obs(self) -> dict[str, Any]:
        # obs["state"]["other"] holds DexSuite's object ground truth; only robot sensors and RGB
        # reach the policy.
        state = self._obs["state"]
        out = {f"{cam}_rgb": _rgb(self._obs["cameras"][cam]["rgb"]) for cam in CAMERAS}
        for part, keys in (
            ("manipulator", ("qpos", "qvel", "eef_pos", "eef_quat")),
            ("gripper", ("qpos", "qvel", "tcp_pos", "tcp_quat")),
        ):
            for key in keys:
                out[f"{part}.{key}"] = _np(state[part][key]).reshape(-1).astype(np.float32)
        out["instruction"] = self.condition(self.entry).instruction
        return out

    def frame(self):
        return _rgb(self._obs["cameras"][MAIN_CAMERA]["rgb"])

    # ------------------------------------------------------------------ scoring
    def check_success(self, entry):
        if entry.success_predicate is not None:
            success = PREDICATES[entry.success_predicate](self.privileged_state(), entry)
            return {"success": bool(success), "rubric": {}}
        rubric = self.monitor.rubric(self.condition(entry))
        return {"success": all(rubric.values()), "rubric": rubric}

    # ------------------------------------------------------------------ state
    def get_state(self):
        physics = []
        for ent in self.env.scene.entities:
            if ent.n_qs:
                physics.append(
                    (_np(ent.get_qpos()).reshape(-1), _np(ent.get_dofs_velocity()).reshape(-1))
                )
        arm = self.env.robot.arm_ctrl
        origin = (
            None
            if getattr(arm, "_origin_pos", None) is None
            else (_np(arm._origin_pos), _np(arm._origin_quat))
        )
        return {
            "task": self._key[0],
            "physics": physics,
            "arm_origin": origin,
            "monitor": self.monitor.get(),
            "last_action": self._last_action.copy(),
            "shift": _np(self.env.shift),
        }

    def set_state(self, state):
        if state["task"] != self._key[0]:
            raise ValueError("cannot restore a snapshot from another scene")
        state = deepcopy(state)
        dev = self.env.device
        physics = iter(state["physics"])
        for ent in self.env.scene.entities:
            if ent.n_qs:
                q, v = next(physics)
                ent.set_qpos(torch.as_tensor(q, dtype=torch.float32, device=dev))
                ent.set_dofs_velocity(torch.as_tensor(v, dtype=torch.float32, device=dev))
        arm = self.env.robot.arm_ctrl
        if state["arm_origin"] is not None:
            arm._origin_pos = torch.as_tensor(
                state["arm_origin"][0], device=dev, dtype=torch.float32
            )
            arm._origin_quat = torch.as_tensor(
                state["arm_origin"][1], device=dev, dtype=torch.float32
            )
        self.monitor.set(state["monitor"])
        self._last_action = state["last_action"]
        self._obs = self.env._make_obs()

    def state_for_comparison(self, state):
        # Physics, event log and controller origin; the task name differs between conditions
        # only through task_kwargs, so it is shared.
        return state

    # ------------------------------------------------------------------ ground truth
    def privileged_state(self) -> PrivilegedState:
        robot_obs = self.env.robot.get_obs()
        grip = robot_obs["gripper"]
        tcp = np.r_[_np(grip["tcp_pos"]).reshape(3), _np(grip["tcp_quat"]).reshape(4)]
        hand = self.env.robot.hand_ctrl
        lo, hi = _np(hand._lo_1d), _np(hand._hi_1d)
        u = np.clip((_np(grip["qpos"]).reshape(-1) - lo) / np.maximum(hi - lo, 1e-9), 0, 1)
        if len(u) == 2:  # parallel gripper: symmetric fingers, open at the outer limits
            opening = float(np.mean(np.abs(2 * u - 1)))
        else:  # dexterous hand: flexion closes it
            opening = float(1.0 - np.mean(u))
        objects = {}
        for name, ent in self.env.entities.items():
            objects[name] = np.r_[_np(ent.get_pos()).reshape(3), _np(ent.get_quat()).reshape(4)]
        return PrivilegedState(
            t=self.monitor.t,
            ee_pose={"main": tcp},
            gripper={"main": opening},
            cameras=self._cameras(),
            object_pose=objects,
            extras={
                "held": list(self.monitor.held),
                "events": dict(self.monitor.first),
                "markers": {k: v.numpy().tolist() for k, v in self.env.marker_pos.items()},
            },
        )

    def _cameras(self) -> dict[str, CameraModel]:
        cams = {}
        for name, cam in self.env.camera_sys._cams.items():
            if name not in CAMERAS:
                continue
            width, height = cam.res
            fy = height / (2.0 * np.tan(np.radians(cam.fov) / 2.0))
            K = np.array([[fy, 0, width / 2.0], [0, fy, height / 2.0], [0, 0, 1.0]])
            T_gl = np.asarray(cam.transform, dtype=np.float64)
            cams[name] = CameraModel(
                name=name, width=width, height=height, K=K, T_world_cam=T_gl @ GL_TO_CV
            )
        return cams

    def reset_objects(self):
        scene = self.scene
        supports = {"table"} | {o.name for o in scene.objects if o.fixed}
        supports |= {b.name for b in scene.blocks}
        pairs = []
        for obj in scene.objects:
            if obj.fixed:
                continue
            contacts = self.env.entities[obj.name].get_contacts()
            for a, b in zip(
                _np(contacts["link_a"]).astype(int).reshape(-1),
                _np(contacts["link_b"]).astype(int).reshape(-1),
                strict=False,
            ):
                for link in (a, b):
                    owner = self._link_owner.get(int(link))
                    if owner and owner != obj.name:
                        pairs.append((obj.name, owner))
        supported = workspace_supported(pairs, supports)
        result = {}
        for obj in scene.objects:
            if obj.fixed:
                continue
            # Velocities are zeroed by _canonicalize; report the motion measured just before.
            linear, angular = self._settle_speeds[obj.name]
            result[obj.name] = ResetObject(
                supported=obj.name in supported, linear_speed=linear, angular_speed=angular
            )
        return result

    def reset_issues(self):
        issues = []
        (x0, x1), (y0, y1) = WORKSPACE_XY
        for obj in self.scene.objects:
            x, y, _ = _np(self.env.entities[obj.name].get_pos()).reshape(3)
            if not (x0 <= x <= x1 and y0 <= y <= y1):
                issues.append(f"{obj.name} is outside the table area ({x:.2f}, {y:.2f})")
        if self.monitor.held:
            issues.append(f"the hand touches {', '.join(self.monitor.held)} after reset")
        # Fixtures (bowl, rack, mat, ...) must not overlap: a hidden target cannot be judged.
        fixtures = [o.name for o in self.scene.objects if o.fixed]
        boxes = {n: self.monitor._support_aabb(n) for n in fixtures}
        for i, a in enumerate(fixtures):
            for b in fixtures[i + 1 :]:
                (alo, ahi), (blo, bhi) = boxes[a], boxes[b]
                dx = min(ahi[0], bhi[0]) - max(alo[0], blo[0])
                dy = min(ahi[1], bhi[1]) - max(alo[1], blo[1])
                if dx > 0.01 and dy > 0.01:
                    issues.append(f"fixtures {a} and {b} overlap ({dx:.2f} x {dy:.2f} m)")
        return issues
