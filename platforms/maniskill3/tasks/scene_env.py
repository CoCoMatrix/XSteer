"""Build each Scene as a ManiSkill3 task: a subclass of its mother task, registered by id.

The subclass keeps the mother's robot placement (Panda at x = -0.615), table, simulation and
cameras, and replaces the objects with the scene's. Success is scored outside ManiSkill by
tasks/monitor.py, so ``evaluate`` reports nothing and episodes never end on success.
"""

from __future__ import annotations

import numpy as np
import sapien
import torch
from mani_skill.envs.tasks import (
    PickCubeEnv,
    PlaceSphereEnv,
    PullCubeEnv,
    PushCubeEnv,
    StackCubeEnv,
    StackPyramidEnv,
)
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import sapien_utils
from mani_skill.utils.building import actors
from mani_skill.utils.registration import REGISTERED_ENVS, register_env
from mani_skill.utils.scene_builder.table import TableSceneBuilder
from mani_skill.utils.structs.pose import Pose
from transforms3d.euler import euler2quat

from ..spec import Obj, Scene

MOTHERS = {
    "PickCube-v1": PickCubeEnv,
    "StackCube-v1": StackCubeEnv,
    "StackPyramid-v1": StackPyramidEnv,
    "PlaceSphere-v1": PlaceSphereEnv,
    "PushCube-v1": PushCubeEnv,
    "PullCube-v1": PullCubeEnv,
}
ROBOT = "panda_wristcam"
IMAGE = 224  # front and wrist camera resolution
MAX_STEPS = 500  # the evaluation loop decides the episode length; this is only a cap
SPAWN_GAP = 0.001  # objects start this far above their support


def _rgba(color) -> list[float]:
    return [*color, 1.0]


def _half3(obj: Obj) -> list[float]:
    h = obj.half
    return list(h) if isinstance(h, (tuple, list)) else [h, h, h]


class SceneTask:
    """Mixin placed before the mother class; ``SCENE`` is set on each registered subclass."""

    SCENE: Scene
    MOTHER: str
    SUPPORTED_ROBOTS = [ROBOT]

    def __init__(self, *args, robot_uids=ROBOT, robot_init_qpos_noise=0.02, **kwargs):
        self.robot_init_qpos_noise = robot_init_qpos_noise
        if "PickCube" in self.MOTHER:
            # PickCube reads its camera and spawn config in __init__, which is skipped below.
            from mani_skill.envs.tasks.tabletop.pick_cube_cfgs import PICK_CUBE_CONFIGS

            cfg = PICK_CUBE_CONFIGS["panda"]
            for key in (
                "cube_half_size",
                "goal_thresh",
                "cube_spawn_half_size",
                "cube_spawn_center",
                "max_goal_height",
                "sensor_cam_eye_pos",
                "sensor_cam_target_pos",
                "human_cam_eye_pos",
                "human_cam_target_pos",
            ):
                setattr(self, key, cfg[key])
        # Skip the mother's __init__ (it may pin its own robot); BaseEnv does the work.
        from mani_skill.envs.sapien_env import BaseEnv

        BaseEnv.__init__(self, *args, robot_uids=robot_uids, **kwargs)

    # ------------------------------------------------------------------ cameras
    @property
    def _default_sensor_configs(self):
        # The front camera of the mother tasks, at a higher resolution.
        pose = sapien_utils.look_at(eye=[0.3, 0, 0.6], target=[-0.1, 0, 0.1])
        return [CameraConfig("base_camera", pose, IMAGE, IMAGE, np.pi / 2, 0.01, 100)]

    @property
    def _default_human_render_camera_configs(self):
        pose = sapien_utils.look_at([0.6, 0.7, 0.6], [0.0, 0.0, 0.35])
        return CameraConfig("render_camera", pose, 512, 512, 1, 0.01, 100)

    def _load_agent(self, options: dict):
        from mani_skill.envs.sapien_env import BaseEnv

        BaseEnv._load_agent(self, options, sapien.Pose(p=[-0.615, 0, 0]))

    # ------------------------------------------------------------------ scene
    def _load_scene(self, options: dict):
        self.table_scene = TableSceneBuilder(self, robot_init_qpos_noise=self.robot_init_qpos_noise)
        self.table_scene.build()
        scene = self.SCENE
        self.objs = {}
        self.bottom = {}  # height of the object's origin above its support
        for obj in scene.objects:
            self.objs[obj.name], self.bottom[obj.name] = self._build_obj(obj)
        self.markers = {}
        for m in scene.markers:
            if m.style == "hidden":
                continue
            if m.style == "goal":
                actor = actors.build_sphere(
                    self.scene,
                    radius=m.radius,
                    color=_rgba(m.color),
                    name=m.name,
                    body_type="kinematic",
                    add_collision=False,
                    initial_pose=sapien.Pose(p=list(m.xyz)),
                )
                # Unlike PickCube, which hides its goal from the cameras, the goal is seen:
                # instructions refer to it.
            elif m.style == "target":
                actor = actors.build_red_white_target(
                    self.scene,
                    radius=m.radius,
                    thickness=1e-3,
                    name=m.name,
                    body_type="kinematic",
                    add_collision=False,
                    initial_pose=sapien.Pose(
                        p=[m.xyz[0], m.xyz[1], 1e-3], q=euler2quat(0, np.pi / 2, 0)
                    ),
                )
            else:  # spot
                builder = self.scene.create_actor_builder()
                builder.add_cylinder_visual(
                    radius=m.radius,
                    half_length=5e-4,
                    material=sapien.render.RenderMaterial(base_color=_rgba(m.color)),
                )
                builder.set_initial_pose(
                    sapien.Pose(p=[m.xyz[0], m.xyz[1], 1e-3], q=euler2quat(0, np.pi / 2, 0))
                )
                actor = builder.build_kinematic(name=m.name)
            self.markers[m.name] = actor
        self.walls = {}
        for w in scene.walls:
            self.walls[w.name] = actors.build_box(
                self.scene,
                half_sizes=[s / 2 for s in w.size],
                color=_rgba(w.color),
                name=w.name,
                body_type="static",
                initial_pose=sapien.Pose(p=list(w.center)),
            )

    def _build_obj(self, obj: Obj):
        pose = sapien.Pose(p=[obj.xy[0], obj.xy[1], 0.5])
        if obj.kind == "cube":
            half = _half3(obj)
            actor = actors.build_box(
                self.scene,
                half_sizes=half,
                color=_rgba(obj.color),
                name=obj.name,
                initial_pose=pose,
            )
            return actor, half[2]
        if obj.kind == "sphere":
            actor = actors.build_sphere(
                self.scene,
                radius=obj.half,
                color=_rgba(obj.color),
                name=obj.name,
                initial_pose=pose,
            )
            return actor, obj.half
        if obj.kind == "ycb":
            builder = actors.get_actor_builder(self.scene, id=f"ycb:{obj.model}")
            builder.set_initial_pose(pose)
            actor = builder.build(name=obj.name)
            mesh = actor.get_first_collision_mesh(to_world_frame=False)
            return actor, float(-mesh.bounds[0][2])
        if obj.kind == "bin":
            return self._build_bin(obj), 0.0
        raise ValueError(f"unknown object kind {obj.kind!r}")

    def _build_bin(self, obj: Obj):
        """A shallow square bin as in PlaceSphere: a floor and four 1 cm rims."""
        t = 0.0025  # half thickness
        inner = obj.half
        builder = self.scene.create_actor_builder()
        mat = sapien.render.RenderMaterial(base_color=_rgba(obj.color))
        parts = [((0, 0, t), (inner + 2 * t, inner + 2 * t, t))]
        for sx, sy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            if sx:
                parts.append(((sx * (inner + t), 0, 2 * t + 0.005), (t, inner + 2 * t, 0.005)))
            else:
                parts.append(((0, sy * (inner + t), 2 * t + 0.005), (inner + 2 * t, t, 0.005)))
        for center, half in parts:
            builder.add_box_collision(sapien.Pose(p=list(center)), list(half))
            builder.add_box_visual(sapien.Pose(p=list(center)), list(half), material=mat)
        builder.set_initial_pose(sapien.Pose(p=[obj.xy[0], obj.xy[1], 0.0]))
        return builder.build_kinematic(name=obj.name)

    # ------------------------------------------------------------------ episode
    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            self.table_scene.initialize(env_idx)
            scene = self.SCENE
            # One xy shift for the whole layout keeps every relation of the design.
            self.shift = (torch.rand(2) * 2 - 1) * scene.jitter
            sx, sy = (float(v) for v in self.shift)
            for obj in scene.objects:
                yaw = np.deg2rad(obj.yaw)
                z = 0.0 if obj.fixed else self.bottom[obj.name] + SPAWN_GAP
                self.objs[obj.name].set_pose(
                    Pose.create_from_pq(
                        p=torch.tensor([[obj.xy[0] + sx, obj.xy[1] + sy, z]]),
                        q=torch.tensor([euler2quat(0, 0, yaw)], dtype=torch.float32),
                    )
                )
            for m in scene.markers:
                if m.name in self.markers:
                    z = m.xyz[2] if m.style == "goal" else 1e-3
                    q = [1, 0, 0, 0] if m.style == "goal" else list(euler2quat(0, np.pi / 2, 0))
                    self.markers[m.name].set_pose(
                        Pose.create_from_pq(
                            p=torch.tensor([[m.xyz[0] + sx, m.xyz[1] + sy, z]]),
                            q=torch.tensor([q], dtype=torch.float32),
                        )
                    )
            # Walls are static and do not shift; the jitter (2 cm) keeps every route open.

    def marker_xyz(self, name: str) -> np.ndarray:
        m = self.SCENE.marker(name)
        sx, sy = (float(v) for v in self.shift)
        return np.array([m.xyz[0] + sx, m.xyz[1] + sy, m.xyz[2]])

    def region_box(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        r = next(r for r in self.SCENE.regions if r.name == name)
        return np.array(r.lo), np.array(r.hi)

    # ------------------------------------------------------------------ no native scoring
    def evaluate(self):
        false = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        return {"success": false, "fail": false}

    def _get_obs_extra(self, info: dict):
        return {"tcp_pose": self.agent.tcp.pose.raw_pose}

    def compute_dense_reward(self, obs, action, info):
        return torch.zeros(self.num_envs, device=self.device)

    def compute_normalized_dense_reward(self, obs, action, info):
        return self.compute_dense_reward(obs, action, info)


def register(scene: Scene) -> type:
    mother = MOTHERS[scene.base_task]
    cls = type(
        scene.task.replace("-", "_"),
        (SceneTask, mother),
        {
            "SCENE": scene,
            "MOTHER": scene.base_task,
            "__doc__": "\n".join(
                [
                    f"mother: {scene.base_task}",
                    f"change: {scene.group} ({scene.split}, {scene.factor})",
                    "success: tasks/monitor.py scores the condition given in task_kwargs",
                ]
            ),
        },
    )
    if scene.task not in REGISTERED_ENVS:
        register_env(scene.task, max_episode_steps=MAX_STEPS)(cls)
    return cls
