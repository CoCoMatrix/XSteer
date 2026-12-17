"""Build a spec.Scene as a DexSuite environment.

Each scene becomes a subclass of its DexSuite mother task, registered in DexSuite's registry
under ``Scene.task``. The subclass keeps the mother's physics timing and replaces its entities
with the scene's. Scoring lives in monitor.py, so the environment never ends an episode by itself
(DexSuite would otherwise reset the scene inside ``step`` and hide the final state).
"""

from __future__ import annotations

import math
import sys

import genesis as gs
import torch
from dexsuite.core.registry import ENV_REG, register_env
from dexsuite.environments.base_env import BaseEnv
from dexsuite.utils import get_object_path

from ..spec import Scene

SETTLE_GAP = 0.002  # objects start this far above their support


def entity_aabb(ent):
    """(lo, hi) of an entity, from its visual mesh when it has no collision geometry."""
    try:
        box = ent.get_AABB()
    except gs.GenesisException:
        box = ent.get_vAABB()
    return box[0], box[1]


def _quat_from_euler_deg(euler):
    """wxyz quaternion for extrinsic x-y-z Euler angles in degrees (Genesis convention)."""
    rx, ry, rz = (math.radians(a) / 2 for a in euler)
    cx, sx, cy, sy, cz, sz = (
        math.cos(rx),
        math.sin(rx),
        math.cos(ry),
        math.sin(ry),
        math.cos(rz),
        math.sin(rz),
    )
    return (
        cx * cy * cz + sx * sy * sz,
        sx * cy * cz - cx * sy * sz,
        cx * sy * cz + sx * cy * sz,
        cx * cy * sz - sx * sy * cz,
    )


class SceneTask:
    """Mixin placed before the mother task class."""

    SCENE: Scene

    def __init__(self, *, robot, cameras, sim, render_mode=None, seed=None):
        mother = sys.modules[self.MOTHER.__module__]
        self.native_horizon = int(getattr(mother, "HORIZON", 200))
        self.entities: dict[str, object] = {}  # objects, fixtures and blocks by name
        self.marker_pos: dict[str, torch.Tensor] = {}
        self.bottom_offset: dict[str, float] = {}  # object origin height above its lowest point
        self.shift = torch.zeros(2, device="cpu")
        BaseEnv.__init__(
            self,
            robot_options=robot,
            cameras_options=cameras,
            sim_options=sim,
            render_mode=render_mode,
            seed=seed,
            sim_dt=getattr(mother, "SIM_DT", 0.01),
            substeps=getattr(mother, "SUBSTEPS", 1),
            horizon=None,
        )

    # ------------------------------------------------------------------ scene
    def _setup_scene(self) -> None:
        scene = self.SCENE
        for obj in scene.objects:
            self.entities[obj.name] = self._add_object(obj)
        self._markers = {}
        for marker in scene.markers:
            if marker.hidden:
                continue
            self._markers[marker.name] = self.scene.add_entity(
                gs.morphs.Sphere(radius=marker.radius, fixed=True, collision=False, pos=marker.xyz),
                surface=gs.surfaces.Default(color=marker.color),
            )
        for block in scene.blocks:
            self.entities[block.name] = self.scene.add_entity(
                gs.morphs.Box(size=block.size, pos=block.center, fixed=True),
                material=gs.materials.Rigid(),
                surface=gs.surfaces.Default(color=block.color),
            )

    def _add_object(self, obj):
        quat = obj.quat or _quat_from_euler_deg(obj.euler)
        pos = (obj.xy[0], obj.xy[1], 1.0)
        if obj.asset == "cube":
            return self.scene.add_entity(
                gs.morphs.Box(size=(obj.size,) * 3, pos=pos, fixed=obj.fixed),
                material=gs.materials.Rigid(),
                surface=gs.surfaces.Default(color=obj.color or (0.8, 0.8, 0.8)),
            )
        if obj.asset == "kitchen/kitchen_mat":
            # The mat mesh is visual only; a thin box carries its collision, as in the mother.
            self._mat_collider = getattr(self, "_mat_collider", {})
            self._mat_collider[obj.name] = self.scene.add_entity(
                gs.morphs.Box(
                    size=(0.48, 0.32, 0.005),
                    pos=(obj.xy[0], obj.xy[1], 0.0025),
                    fixed=True,
                    visualization=False,
                ),
                material=gs.materials.Rigid(),
            )
            collision = False
        else:
            collision = obj.collision
        kw = {}
        if obj.color is not None:
            kw["surface"] = gs.surfaces.Default(color=obj.color)
        return self.scene.add_entity(
            gs.morphs.MJCF(
                file=str(get_object_path(obj.asset, prefer="mjcf")),
                scale=obj.scale,
                pos=pos,
                quat=quat,
                collision=collision,
                visualization=True,
            ),
            material=gs.materials.Rigid(),
            **kw,
        )

    def _on_episode_start(self, envs_idx) -> None:
        scene = self.SCENE
        # torch was seeded by BaseEnv.reset(seed); one draw shifts the whole layout.
        self.shift = (torch.rand(2, device="cpu") * 2.0 - 1.0) * scene.jitter
        dx, dy = float(self.shift[0]), float(self.shift[1])
        for obj in scene.objects:
            ent = self.entities[obj.name]
            quat = obj.quat or _quat_from_euler_deg(obj.euler)
            ent.set_quat(torch.tensor(quat, dtype=torch.float32), envs_idx=envs_idx)
            if obj.name not in self.bottom_offset:
                ent.set_pos(torch.tensor([obj.xy[0], obj.xy[1], 1.0]), envs_idx=envs_idx)
                lo = entity_aabb(ent)[0]
                self.bottom_offset[obj.name] = float(1.0 - lo[2])
            z = obj.z + self.bottom_offset[obj.name] + (0.0 if obj.fixed else SETTLE_GAP)
            ent.set_pos(torch.tensor([obj.xy[0] + dx, obj.xy[1] + dy, z]), envs_idx=envs_idx)
            if not obj.fixed:
                ent.zero_all_dofs_velocity(envs_idx=envs_idx)
            if obj.asset == "kitchen/kitchen_mat":
                self._mat_collider[obj.name].set_pos(
                    torch.tensor([obj.xy[0] + dx, obj.xy[1] + dy, obj.z + 0.0025]),
                    envs_idx=envs_idx,
                )
        for marker in scene.markers:
            pos = torch.tensor(
                [marker.xyz[0] + dx, marker.xyz[1] + dy, marker.xyz[2]], device="cpu"
            )
            self.marker_pos[marker.name] = pos
            if marker.name in self._markers:
                self._markers[marker.name].set_pos(pos, envs_idx=envs_idx)
        for block in scene.blocks:
            c = block.center
            self.entities[block.name].set_pos(
                torch.tensor([c[0] + dx, c[1] + dy, c[2]]), envs_idx=envs_idx
            )

    def region(self, name: str):
        for region in self.SCENE.regions:
            if region.name == name:
                d = torch.tensor([float(self.shift[0]), float(self.shift[1]), 0.0], device="cpu")
                return (
                    torch.tensor(region.lo, device="cpu") + d,
                    torch.tensor(region.hi, device="cpu") + d,
                )
        raise KeyError(name)

    # ------------------------------------------------------------------ no native scoring
    def _get_extra_obs(self):
        return {}

    def _compute_reward(self, _obs):
        return torch.zeros(self.n_envs, device=self.device)

    def _get_info(self, _obs):
        return {"episode": {"step": self._t, "horizon": self.native_horizon}}

    def _step(self) -> None:
        pass

    def _is_success(self, _obs):
        return torch.zeros(self.n_envs, dtype=torch.bool, device=self.device)

    def _is_failure(self, _obs):
        return torch.zeros(self.n_envs, dtype=torch.bool, device=self.device)


def register(scene: Scene) -> type:
    """Register ``scene`` as a DexSuite task and return its class."""
    name = scene.task
    if name in ENV_REG:
        return ENV_REG[name]
    mother = ENV_REG[scene.base_task]
    doc = (
        f"Mother task: {scene.base_task}.\n"
        f"Change: {scene.factor} (design {scene.group}).\n"
        "Success: monitor.Monitor.success for the entry's condition."
    )
    cls = type(
        "".join(part.title() for part in name.split("_")),
        (SceneTask, mother),
        {"SCENE": scene, "MOTHER": mother, "__doc__": doc, "__module__": __name__},
    )
    register_env(name)(cls)
    return cls
