"""DexJoCo v1.1 native Gym bridge (Python 3.12); no LeRobot dependency at import."""

from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from xsteer.platform import Capabilities, PlatformAdapter, PrivilegedState
from xsteer.schema.suite import SuiteEntry

TASK_CLASSES = {
    "water_plant": "WaterPlantEnv",
    "fold_glasses": "FoldGlassesEnv",
    "click_mouse": "ClickMouseEnv",
    "pinch_tongs": "PinchTongsEnv",
    "pick_bucket": "PickBucketEnv",
    "hammer_nail": "HammerNailEnv",
    "bimanual_microwave_cook": "BimanualMicrowaveCookEnv",
    "bimanual_unlock_ipad": "BimanualUnlockIpadEnv",
    "bimanual_hanoi": "BimanualHanoiEnv",
    "bimanual_assembly": "BimanualAssemblyEnv",
    "bimanual_photograph": "BimanualPhotographEnv",
}


class DexJoCoAdapter(PlatformAdapter):
    name = "dexjoco"
    capabilities = Capabilities(
        object_gt="gt",
        has_expert=False,
        arms=["main"],
        cameras=["ego", "ego_left", "ego_right", "wrist"],
    )

    def __init__(self, *, render_mode=None, render_size=640, grasp_center_palm_m=None):
        self.env = None
        self.entry = None
        self.observation = None
        self.info = {}
        self.render_mode = render_mode or os.environ.get("XSTEER_DEXJOCO_RENDER_MODE", "rgb_array")
        self.render_size = render_size
        self.grasp_center_palm_m = grasp_center_palm_m
        calibration = os.environ.get("XSTEER_DEXJOCO_CALIBRATION")
        if grasp_center_palm_m is None and calibration:
            self.grasp_center_palm_m = json.loads(Path(calibration).read_text())[
                "grasp_center_palm_m"
            ]

    def reset(self, entry: SuiteEntry, seed: int) -> dict[str, Any]:
        from platforms.dexjoco.tasks import TASKS

        if entry.platform != self.name or entry.task not in TASK_CLASSES | TASKS:
            raise ValueError("Expected an official DexJoCo v1.1 task")
        allowed = {"randomize", "randomize_dynamics", "initial_state"}
        if entry.task in TASKS:
            allowed.add("condition")
        if set(entry.task_kwargs) - allowed:
            raise ValueError("Unsupported DexJoCo variant parameters")
        if self.env is not None:
            self.env.close()
        kwargs = {}
        base_task = entry.task
        if entry.task in TASKS:
            module_name, class_name, base_task = TASKS[entry.task]
            module = importlib.import_module(f"platforms.dexjoco.tasks.{module_name}")
            cls = getattr(module, class_name)
            kwargs["condition"] = entry.task_kwargs["condition"]
        else:
            module = importlib.import_module(f"dexjoco.envs.{entry.task}")
            cls = getattr(module, TASK_CLASSES[entry.task])
        self.env = cls(
            render_mode="none" if self.render_mode == "on_demand" else self.render_mode,
            action_format="quaternion",
            render_width=self.render_size,
            render_height=self.render_size,
            randomize=entry.task_kwargs.get("randomize", False),
            randomize_dynamics=entry.task_kwargs.get("randomize_dynamics", False),
            seed=seed,
            **kwargs,
        )
        self.entry = entry
        options = None
        if "initial_state" in entry.task_kwargs:
            options = {"initial_state": entry.task_kwargs["initial_state"]}
        self.observation, self.info = self.env.reset(seed=seed, options=options)
        self.capabilities = self.capabilities.model_copy(
            update={
                "arms": ["left", "right"] if base_task.startswith("bimanual_") else ["main"],
                "cameras": list(self.observation.get("pixels", {}))
                or (
                    ["ego", "wrist_left", "wrist_right"]
                    if base_task.startswith("bimanual_")
                    else ["ego", "ego_left", "ego_right", "wrist"]
                ),
            }
        )
        return self._observation()

    def _observation(self):
        return dict(self.observation, instruction=self.entry.instruction)

    def step(self, action: np.ndarray) -> dict[str, Any]:
        action = np.asarray(action, dtype=np.float64)
        if action.shape != self.env.action_space.shape or not np.isfinite(action).all():
            raise ValueError("Invalid native quaternion action")
        self.observation, reward, terminated, truncated, self.info = self.env.step(action)
        return dict(self._observation(), reward=reward, terminated=terminated, truncated=truncated)

    def noop_action(self) -> np.ndarray:
        # Native quaternion observations use the same pose/hand ordering as
        # actions; they are measured sensors, not the mocap command target.
        state = np.asarray(self.observation["agent_pos"], dtype=np.float64)
        if state.shape != self.env.action_space.shape or not np.isfinite(state).all():
            raise ValueError("Native measured state does not match quaternion action layout")
        return state.copy()

    def frame(self) -> np.ndarray:
        if self.render_mode == "on_demand":
            self.env.render_mode = "rgb_array"
            try:
                return self.env.render().copy()
            finally:
                self.env.render_mode = "none"
        if "pixels" not in self.observation:
            raise RuntimeError("Rendering was disabled")
        return self.observation["pixels"]["ego"].copy()

    def privileged_state(self) -> PrivilegedState:
        if self.grasp_center_palm_m is None:
            raise NotImplementedError(
                "Supply contact-calibrated grasp centres; native flange poses are not TCPs"
            )
        from scipy.spatial.transform import Rotation

        from xsteer.schema.annotation import CameraModel

        model, data = self.env.model, self.env.data
        dual = self.env.task.startswith("bimanual_")
        poses = {}
        for arm in self.capabilities.arms:
            body = model.body(f"allegro_palm_{arm}" if dual else "allegro_palm").id
            side = arm if dual else "right"
            offset = np.asarray(self.grasp_center_palm_m[side], dtype=float)
            if offset.shape != (3,) or not np.isfinite(offset).all():
                raise ValueError(f"Invalid grasp-centre calibration for {side}")
            quat = data.xquat[body].copy()
            position = data.xpos[body] + Rotation.from_quat(quat[[1, 2, 3, 0]]).apply(offset)
            poses[arm] = np.r_[position, quat]
        camera_names = (
            {"ego": "back", "wrist_left": "handcam_rgb_left", "wrist_right": "handcam_rgb_right"}
            if dual
            else {"ego": "front", "ego_left": "left", "ego_right": "right", "wrist": "handcam_rgb"}
        )
        cameras = {}
        for role in self.capabilities.cameras:
            camera = model.camera(camera_names[role]).id
            transform = np.eye(4)
            transform[:3, :3] = data.cam_xmat[camera].reshape(3, 3) @ np.diag([1, -1, -1])
            transform[:3, 3] = data.cam_xpos[camera]
            size = self.render_size
            focal = size / (2 * np.tan(np.deg2rad(model.cam_fovy[camera]) / 2))
            cameras[role] = CameraModel(
                name=role,
                width=size,
                height=size,
                K=[[focal, 0, size / 2], [0, focal, size / 2], [0, 0, 1]],
                T_world_cam=transform.tolist(),
            )
        return PrivilegedState(
            t=self.env.state_machine.step_count,
            ee_pose=poses,
            gripper={},
            cameras=cameras,
            object_pose={
                model.body(i).name: np.r_[data.xpos[i], data.xquat[i]]
                for i in range(1, model.nbody)
            },
            extras={"native_info": self.info, "calibration_offsets": self.grasp_center_palm_m},
        )

    def check_success(self, entry: SuiteEntry) -> dict[str, Any]:
        if entry.task != self.entry.task:
            raise ValueError("Success requested for a different task")
        if entry.success_predicate:
            from platforms.dexjoco.predicates import PREDICATES

            success = bool(PREDICATES[entry.success_predicate](self.privileged_state(), entry))
        else:
            success = bool(self.info["is_success"])
        return {"success": success, "rubric": {"native_success": success}}

    def get_state(self):
        from platforms.dexjoco.snapshot import capture

        return capture(self.env, self.info)

    def set_state(self, state):
        from platforms.dexjoco.snapshot import restore

        self.observation, self.info = restore(self.env, state)

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env = None
