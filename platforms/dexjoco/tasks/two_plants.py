"""Select one of two native plants without changing the spray proxy radius."""

import xml.etree.ElementTree as ET
from copy import deepcopy

import mujoco
import numpy as np
from dexjoco.common import ASSET_ROOT
from dexjoco.envs.water_plant import XML_PATH, WaterPlantEnv, WaterPlantStateMachine


def two_plant_model():
    """Append an identical static plant, keeping the native bodies in order."""
    root = ET.fromstring(mujoco.MjSpec.from_file(str(XML_PATH)).to_xml())
    compiler = root.find("compiler")
    compiler.set("meshdir", str(ASSET_ROOT))
    compiler.set("texturedir", str(ASSET_ROOT))
    world = root.find("worldbody")
    plant = deepcopy(world.find("body[@name='plant']"))
    for element in plant.iter():
        if "name" in element.attrib:
            element.set("name", "other_" + element.get("name"))
    world.append(plant)
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


class TwoPlantsEnv(WaterPlantEnv):
    """Mother task: water_plant.
    Change: two identical plants, selected by left/right in the initial front view.
    Success: native trigger duration at only the selected region, no off-target pull.
    """

    def __init__(self, *, condition, **kwargs):
        if condition not in ("A", "B"):
            raise ValueError("Expected plant condition A or B")
        self.condition = condition
        super().__init__(**kwargs)
        self.model = two_plant_model()
        self.data = mujoco.MjData(self.model)
        self.plant_ids = [self.model.body(name).id for name in ("plant", "other_plant")]
        self.plant_order = [0, 1]
        self.spray_history = []
        self.spray_failed = False

    @property
    def selected_index(self):
        return self.plant_order[0 if self.condition == "A" else 1]

    def reset(self, **kwargs):
        _, info = super().reset(**kwargs)
        centre = self.model.body("plant").pos.copy()
        # Keep both pots on the table and clear of the native grasp approach.
        centre[0] = 0.12
        for index, body_id in enumerate(self.plant_ids):
            self.model.body_pos[body_id] = centre
            self.model.body_pos[body_id, 1] = -0.25 if index == 0 else 0.25
            self.model.body_quat[body_id] = self.model.body_quat[self.plant_ids[0]]
        mujoco.mj_forward(self.model, self.data)
        rotation = self.data.cam_xmat[self.front_camera_id].reshape(3, 3)
        points = (
            self.data.xpos[self.plant_ids] - self.data.cam_xpos[self.front_camera_id]
        ) @ rotation
        self.plant_order = np.argsort(points[:, 0] / -points[:, 2]).tolist()
        self.spray_history = []
        self.spray_failed = False
        info["initial_state"]["orig_plant_pose"] = np.r_[
            self.model.body_pos[self.plant_ids[0]], self.model.body_quat[self.plant_ids[0]]
        ]
        info["variant_plant_poses"] = np.c_[
            self.model.body_pos[self.plant_ids], self.model.body_quat[self.plant_ids]
        ].tolist()
        return self.observation(), info

    def hit_regions(self):
        delta = self.data.site_xpos[self.ref_site_id] - self.data.xpos[self.plant_ids]
        return (
            (np.sum(delta[:, :2] ** 2, axis=1) <= 0.2**2) & (np.abs(delta[:, 2]) <= 0.2)
        ).tolist()

    def spray_hits_plant(self):
        hits = self.hit_regions()
        return hits[self.selected_index] and sum(hits) == 1

    def step(self, action):
        obs, _, terminated, truncated, info = super().step(action)
        hits = self.hit_regions()
        trigger = float(self.data.sensor("spray_joint_0_pos").data[0])
        self.spray_history.append({"trigger": trigger, "hits": hits})
        self.spray_failed |= self.state_machine.trigger_pulled and not self.spray_hits_plant()
        success = info["is_success"] and not self.spray_failed
        return (
            obs,
            float(success),
            terminated or self.spray_failed,
            truncated,
            {
                "is_success": bool(success),
                "off_target_failure": bool(self.spray_failed),
                "hit_regions": hits,
                "selected_index": self.selected_index,
                "trigger": trigger,
                "success_steps": self.state_machine.success_steps,
            },
        )

    def rescore_history(self):
        machine = WaterPlantStateMachine()
        failed = success = False
        for fact in self.spray_history:
            inside = fact["hits"][self.selected_index] and sum(fact["hits"]) == 1
            success, _, _ = machine.update(fact["trigger"], inside)
            failed |= machine.trigger_pulled and not inside
        self.state_machine = machine
        self.spray_failed = failed
        return {
            "is_success": bool(success and not failed),
            "off_target_failure": bool(failed),
            "selected_index": self.selected_index,
            "success_steps": machine.success_steps,
        }
