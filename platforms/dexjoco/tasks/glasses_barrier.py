"""A common physical barrier requiring over/side transport of folded glasses."""

import xml.etree.ElementTree as ET

import mujoco
from dexjoco.common import ASSET_ROOT
from dexjoco.envs.fold_glasses import XML_PATH, FoldGlassesEnv

from platforms.dexjoco.geometry import descendants, visual_bounds
from platforms.dexjoco.tasks.barrier_route import BarrierRoute
from platforms.dexjoco.tasks.glasses_region import GlassesRegionEnv


def barrier_model():
    root = ET.fromstring(mujoco.MjSpec.from_file(str(XML_PATH)).to_xml())
    for name in ("meshdir", "texturedir"):
        root.find("compiler").set(name, str(ASSET_ROOT))
    body = ET.SubElement(
        root.find("worldbody"), "body", name="route_barrier", pos="-0.24 0.04 1.05"
    )
    ET.SubElement(
        body,
        "geom",
        name="route_barrier",
        type="box",
        size="0.16 0.01 0.11",
        rgba="0.2 0.35 0.8 1",
        contype="1",
        conaffinity="1",
    )
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


class GlassesBarrierEnv(GlassesRegionEnv):
    """Mother task: fold_glasses.
    Change: same barrier for both conditions, with upper and negative-x side passages.
    Success: only the selected passage, no hand/glasses contact, full stable case placement.
    """

    def __init__(self, *, condition, **kwargs):
        super().__init__(condition=condition, **kwargs)
        offsamples = self.model.vis.quality.offsamples
        self.model = barrier_model()
        self.model.vis.quality.offsamples = offsamples
        self.data = mujoco.MjData(self.model)
        self.barrier_geom_id = self.model.geom("route_barrier").id
        self.barrier_body_id = self.model.body("route_barrier").id
        self.route_hand_root = self.model.body("allegro_attachment").id
        self.route_hand_bodies = descendants(self.model, self.route_hand_root)
        self.barrier_collision = False
        self.first_barrier_contact = None
        self.step_hand_contact = False
        self.motion_history = []

    def reset(self, **kwargs):
        self.barrier_collision = False
        self.first_barrier_contact = None
        self.step_hand_contact = False
        _, info = super().reset(**kwargs)
        table = self.model.geom("table_collision").id
        surface = self.data.geom_xpos[table, 2] + self.model.geom_size[table, 2]
        self.model.body_pos[self.barrier_body_id] = [-0.24, 0.04, surface + 0.11]
        mujoco.mj_forward(self.model, self.data)
        self.route = self.new_route()
        self.motion_placement_steps = 0
        self.motion_history = [self.motion_facts(False)]
        self.route.update(self.motion_history[0])
        info.update(
            is_success=False, barrier_bounds=[self.route.low.tolist(), self.route.high.tolist()]
        )
        return self.observation(), info

    def new_route(self):
        position = self.data.geom_xpos[self.barrier_geom_id]
        size = self.model.geom_size[self.barrier_geom_id]
        return BarrierRoute(self.condition, position - size, position + size)

    def record_contacts(self):
        for contact in self.data.contact[: self.data.ncon]:
            a, b = map(int, contact.geom)
            ba, bb = int(self.model.geom_bodyid[a]), int(self.model.geom_bodyid[b])
            if (ba in self.route_hand_bodies and bb in self.target_bodies) or (
                bb in self.route_hand_bodies and ba in self.target_bodies
            ):
                self.step_hand_contact = True
            if (
                a == self.barrier_geom_id and bb in self.route_hand_bodies | self.target_bodies
            ) or (b == self.barrier_geom_id and ba in self.route_hand_bodies | self.target_bodies):
                if not self.barrier_collision:
                    other = b if a == self.barrier_geom_id else a
                    self.first_barrier_contact = {
                        "time": float(self.data.time),
                        "body": self.model.body(int(self.model.geom_bodyid[other])).name,
                        "geom_id": other,
                        "distance": float(contact.dist),
                    }
                self.barrier_collision = True

    def apply_arm_control(self):
        # Native step calls this before each physics substep. Reading contacts
        # here and once after native step includes all substeps without replacing
        # native dynamics or altering the controller.
        self.record_contacts()
        super().apply_arm_control()

    def motion_facts(self, native_success):
        placement = self.placement_facts(native_success)
        bounds = {}
        for key, body in (
            ("glass_bounds", self.glass_body_id),
            ("hand_bounds", self.route_hand_root),
        ):
            bounds[key] = [
                v.tolist()
                for v in visual_bounds(self.model, self.data.geom_xpos, self.data.geom_xmat, body)
            ]
        return {
            **bounds,
            "placement": placement,
            "folded": min(placement["fold_angles"]) > 1.1,
            "held": self.step_hand_contact or not placement["released"],
            "collision": self.barrier_collision,
            "first_contact": self.first_barrier_contact,
        }

    def advance_motion(self, fact):
        route_ok = self.route.update(fact)
        place = fact["placement"]
        good = (
            route_ok and fact["folded"] and all(place[k] for k in ("inside", "released", "stable"))
        )
        self.motion_placement_steps = self.motion_placement_steps + 1 if good else 0
        return {
            "is_success": self.motion_placement_steps >= 50,
            "native_success": place["native_success"],
            "route_failed": self.route.failed,
            "crossed": self.route.crossed,
            "barrier_collision": self.barrier_collision,
            "placement_steps": self.motion_placement_steps,
            "motion": fact,
            "placement": place,
        }

    def step(self, action):
        self.step_hand_contact = False
        obs, _, _, truncated, info = FoldGlassesEnv.step(self, action)
        self.record_contacts()
        fact = self.motion_facts(info["is_success"])
        self.motion_history.append(fact)
        result = self.advance_motion(fact)
        return obs, float(result["is_success"]), result["is_success"], truncated, result

    def rescore_history(self):
        self.route = self.new_route()
        self.motion_placement_steps = 0
        result = {"is_success": False}
        for fact in self.motion_history:
            result = self.advance_motion(fact)
        return result
