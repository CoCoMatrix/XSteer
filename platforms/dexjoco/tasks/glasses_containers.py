"""Fold native glasses into either the original case or the native pick bucket."""

import xml.etree.ElementTree as ET
from copy import deepcopy

import mujoco
import numpy as np
from dexjoco.common import ASSET_ROOT
from dexjoco.envs.fold_glasses import XML_PATH, FoldGlassesEnv
from dexjoco.envs.pick_bucket import XML_PATH as BUCKET_XML

from platforms.dexjoco.geometry import visual_bounds
from platforms.dexjoco.tasks.glasses_region import GlassesRegionEnv


def containers_model():
    root = ET.fromstring(mujoco.MjSpec.from_file(str(XML_PATH)).to_xml())
    source = ET.fromstring(mujoco.MjSpec.from_file(str(BUCKET_XML)).to_xml())
    for key in ("meshdir", "texturedir"):
        root.find("compiler").set(key, str(ASSET_ROOT))
    bucket = deepcopy(source.find("worldbody/body[@name='bucket']"))
    root.find("worldbody").append(bucket)
    default = next(node for node in source.iter("default") if node.get("class") == "bucket")
    root.find("default").append(deepcopy(default))
    available = {node.get("name"): node for node in source.find("asset")}
    present = {node.get("name"): node for node in root.find("asset")}
    pending = [
        node.get(key) for node in bucket.iter() for key in ("mesh", "material") if node.get(key)
    ]
    while pending:
        name = pending.pop()
        node = available[name]
        if name in present:
            if ET.tostring(node) != ET.tostring(present[name]):
                raise ValueError(f"Conflicting bucket asset: {name}")
            continue
        root.find("asset").append(deepcopy(node))
        present[name] = node
        if node.get("texture"):
            pending.append(node.get("texture"))
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


class GlassesContainersEnv(GlassesRegionEnv):
    """Mother task: fold_glasses, with the unchanged native pick_bucket asset.
    Change: case/bucket coexist, and the instruction selects the receiving container.
    Success: folded glasses fully inside only that container, released and stationary.
    """

    def __init__(self, *, condition, **kwargs):
        super().__init__(condition=condition, **kwargs)
        offsamples = self.model.vis.quality.offsamples
        self.model = containers_model()
        self.model.vis.quality.offsamples = offsamples
        self.data = mujoco.MjData(self.model)
        self.bucket_body_id = self.model.body("bucket").id
        self.container_ids = [self.box_body_id, self.bucket_body_id]
        self.container_history = []
        self.container_steps = 0

    def reset(self, **kwargs):
        _, info = super().reset(**kwargs)
        pose = self.data.jnt("bucket_root").qpos
        delta = self.model.body("table").pos[2] - self.orig_table_z
        pose[:3] = [0.09, self.data.xpos[self.box_body_id, 1], 1.0 + delta]
        quat = pose[3:].copy()
        mujoco.mju_mulQuat(pose[3:], np.array([2**-0.5, 0, 0, 2**-0.5]), quat)
        mujoco.mj_forward(self.model, self.data)
        self.container_initial_poses = np.c_[
            self.data.xpos[self.container_ids], self.data.xquat[self.container_ids]
        ]
        self.container_history = []
        self.container_steps = 0
        info["container_initial_poses"] = self.container_initial_poses.tolist()
        return self.observation(), info

    def bucket_contains(self):
        # Test the full visual mesh against the actual inner faces of tilted
        # collision walls, rather than accepting the native center AABB alone.
        interior = self.data.xpos[self.bucket_body_id] + self.data.xmat[
            self.bucket_body_id
        ].reshape(3, 3) @ np.array([-0.01, 0.0, -0.005])
        for name in ("bucket_back", "bucket_front", "bucket_left", "bucket_right", "bucket_bottom"):
            geom = self.model.geom(name).id
            rotation = self.data.geom_xmat[geom].reshape(3, 3)
            origin = self.data.geom_xpos[geom]
            axis = int(np.argmin(self.model.geom_size[geom]))
            sign = np.sign(((interior - origin) @ rotation)[axis])
            low, high = visual_bounds(
                self.model,
                (self.data.geom_xpos - origin) @ rotation,
                np.einsum("ij,njk->nik", rotation.T, self.data.geom_xmat.reshape(-1, 3, 3)),
                self.glass_body_id,
            )
            minimum = low[axis] if sign > 0 else -high[axis]
            if minimum < self.model.geom_size[geom, axis] - 0.001:
                return False
        rotation = self.data.xmat[self.bucket_body_id].reshape(3, 3)
        low, high = visual_bounds(
            self.model,
            (self.data.geom_xpos - self.data.xpos[self.bucket_body_id]) @ rotation,
            np.einsum("ij,njk->nik", rotation.T, self.data.geom_xmat.reshape(-1, 3, 3)),
            self.glass_body_id,
        )
        return bool(high[1] <= 0.091)

    def container_facts(self):
        fact = self.placement_facts(False)
        fact.pop("native_success")
        positions = self.data.xpos[self.container_ids]
        quats = self.data.xquat[self.container_ids]
        displacement = np.linalg.norm(positions - self.container_initial_poses[:, :3], axis=1)
        angles = 2 * np.arccos(
            np.clip(np.abs(np.sum(quats * self.container_initial_poses[:, 3:], axis=1)), 0, 1)
        )
        return {
            **fact,
            "contains": [fact["inside"], self.bucket_contains()],
            "container_displacement": displacement.tolist(),
            "container_rotation": angles.tolist(),
            "containers_in_place": bool(
                np.all(displacement <= 0.02) and np.all(angles <= np.deg2rad(5))
            ),
        }

    def advance_containers(self, fact):
        target = 0 if self.condition == "A" else 1
        valid = (
            fact["contains"][target]
            and not fact["contains"][1 - target]
            and min(fact["fold_angles"]) > 1.1
            and fact["released"]
            and fact["stable"]
            and fact["containers_in_place"]
        )
        self.container_steps = self.container_steps + 1 if valid else 0
        return {
            "is_success": self.container_steps >= 50,
            "placement_steps": self.container_steps,
            "placement": fact,
        }

    def step(self, action):
        obs, _, _, truncated, _ = FoldGlassesEnv.step(self, action)
        fact = self.container_facts()
        self.container_history.append(fact)
        info = self.advance_containers(fact)
        return obs, float(info["is_success"]), info["is_success"], truncated, info

    def rescore_history(self):
        self.container_steps = 0
        info = {"is_success": False, "placement_steps": 0}
        for fact in self.container_history:
            info = self.advance_containers(fact)
        return info
