"""Pattern-selected food placement followed by native bucket lifting."""

import xml.etree.ElementTree as ET
from copy import deepcopy
from io import BytesIO

import mujoco
import numpy as np
from dexjoco.common import ASSET_ROOT
from dexjoco.envs.pick_bucket import LIFT_HEIGHT, XML_PATH, PickBucketEnv
from PIL import Image

from platforms.dexjoco.geometry import visual_bounds


def build_model():
    root = ET.fromstring(mujoco.MjSpec.from_file(str(XML_PATH)).to_xml())
    for name in ("meshdir", "texturedir"):
        root.find("compiler").set(name, str(ASSET_ROOT))
    original = root.find("worldbody/body[@name='boxed_food_0']")
    other = deepcopy(original)
    for element in other.iter():
        if "name" in element.attrib:
            element.set("name", "other_" + element.get("name"))
    root.find("worldbody").append(other)
    assets = {}
    yy, xx = np.indices((128, 128))
    for body, pattern, mask in [
        (original, "striped", (xx // 16) % 2),
        (other, "checkered", (xx // 16 + yy // 16) % 2),
    ]:
        pixels = np.repeat(np.where(mask[..., None], 220, 65), 3, axis=2).astype(np.uint8)
        stream = BytesIO()
        Image.fromarray(pixels).save(stream, format="PNG")
        filename = f"{pattern}.png"
        assets[str(ASSET_ROOT / filename)] = stream.getvalue()
        ET.SubElement(root.find("asset"), "texture", name=pattern, type="2d", file=filename)
        ET.SubElement(
            root.find("asset"),
            "material",
            name=pattern,
            texture=pattern,
            texrepeat="1 1",
            texuniform="false",
            rgba="1 1 1 1",
        )
        for geom in body.findall("geom"):
            if geom.get("group") == "1":
                geom.set("material", pattern)
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"), assets)


class TwoFoodsEnv(PickBucketEnv):
    """Mother task: pick_bucket.
    Change: identical striped/checkered foods with seed-swapped positions.
    Success: selected food fully inside then bucket lifted; other food stays put.
    """

    def __init__(self, *, condition, **kwargs):
        if condition not in ("A", "B"):
            raise ValueError("Expected food condition A or B")
        self.condition = condition
        super().__init__(**kwargs)
        offsamples = self.model.vis.quality.offsamples
        self.model = build_model()
        self.model.vis.quality.offsamples = offsamples
        self.data = mujoco.MjData(self.model)
        self.food_ids = [self.model.body(n).id for n in ("boxed_food_0", "other_boxed_food_0")]
        self.food_history = []

    @property
    def selected_index(self):
        return 0 if self.condition == "A" else 1

    def reset(self, **kwargs):
        _, info = super().reset(**kwargs)
        first = self.data.jnt("boxed_food_0_freejoint").qpos
        second = self.data.jnt("other_boxed_food_0_freejoint").qpos
        second[:] = first
        second[1] += 0.25
        if self.reset_rng.randint(2):
            first[:], second[:] = second.copy(), first.copy()
        # Native dynamics randomization changes the original food mass only.
        # Both instances must retain the same sampled physical parameters.
        self.model.body_mass[self.food_ids[1]] = self.model.body_mass[self.food_ids[0]]
        self.model.body_inertia[self.food_ids[1]] = self.model.body_inertia[self.food_ids[0]]
        mujoco.mj_forward(self.model, self.data)
        self.food_initial_positions = self.data.xpos[self.food_ids].copy()
        self.food_history = []
        info["variant_food_poses"] = np.c_[
            self.data.xpos[self.food_ids], self.data.xquat[self.food_ids]
        ].tolist()
        return self.observation(), info

    def facts(self):
        corners = self.data.site_xpos[self.bucket_site_ids]
        rotation = self.data.xmat[self.bucket_body_id].reshape(3, 3)
        origin = self.data.xpos[self.bucket_body_id]
        local_corners = (corners - origin) @ rotation
        low, high = local_corners.min(axis=0), local_corners.max(axis=0)
        positions = (self.data.geom_xpos - origin) @ rotation
        matrices = np.einsum("ij,njk->nik", rotation.T, self.data.geom_xmat.reshape(-1, 3, 3))
        inside = []
        for body in self.food_ids:
            lo, hi = visual_bounds(self.model, positions, matrices, body)
            center = self.data.xpos[body]
            native_inside = np.all(center >= corners.min(axis=0)) and np.all(
                center <= corners.max(axis=0)
            )
            inside.append(bool(native_inside and np.all(lo >= low) and np.all(hi <= high)))
        return {
            "inside": inside,
            "lifted": bool(np.all(corners[::2, 2] - self.initial_bottom_heights >= LIFT_HEIGHT)),
            "displacement": np.linalg.norm(
                self.data.xpos[self.food_ids] - self.food_initial_positions, axis=1
            ).tolist(),
        }

    def rescore_history(self):
        target = self.selected_index
        inserted = False
        success = False
        for fact in self.food_history:
            if fact["inside"][target] and not fact["lifted"]:
                inserted = True
            success = bool(
                inserted
                and fact["inside"][target]
                and fact["lifted"]
                and not fact["inside"][1 - target]
                and fact["displacement"][1 - target] <= 0.02
            )
        return {
            "is_success": success,
            "selected_index": target,
            "inserted_before_lift": inserted,
            **(self.food_history[-1] if self.food_history else {}),
        }

    def step(self, action):
        observation, _, _, truncated, _ = super().step(action)
        self.food_history.append(self.facts())
        info = self.rescore_history()
        success = info["is_success"]
        return observation, float(success), success, truncated, info
