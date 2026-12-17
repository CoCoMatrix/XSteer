"""Shared guard with camera-defined side passages and native downward impacts."""

import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from dexjoco.common import ASSET_ROOT
from dexjoco.envs.hammer_nail import XML_PATH, HammerNailEnv

from platforms.dexjoco.geometry import descendants, visual_bounds
from platforms.dexjoco.tasks.side_passage import SidePassage


def guard_model():
    root = ET.fromstring(mujoco.MjSpec.from_file(str(XML_PATH)).to_xml())
    for key in ("meshdir", "texturedir"):
        root.find("compiler").set(key, str(ASSET_ROOT))
    body = ET.SubElement(root.find("worldbody"), "body", name="guard", pos="-0.25 -0.285 1.1")
    ET.SubElement(
        body,
        "geom",
        name="guard",
        type="box",
        size="0.05 0.01 0.15",
        rgba="0.2 0.35 0.8 1",
        contype="1",
        conaffinity="1",
    )
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


class HammerGuardEnv(HammerNailEnv):
    """Mother task: hammer_nail. Only the commanded entry passage differs.

    Preserve native contact/velocity-driven nail depth. Reject guard contacts or
    any carried-tool crossing outside the selected passage.
    """

    def __init__(self, *, condition, **kwargs):
        if condition not in ("A", "B"):
            raise ValueError("Expected A (camera-left) or B (camera-right)")
        self.condition = condition
        super().__init__(**kwargs)
        samples = self.model.vis.quality.offsamples
        self.model = guard_model()
        self.model.vis.quality.offsamples = samples
        self.data = mujoco.MjData(self.model)
        self.guard_geom = self.model.geom("guard").id
        self.guard_body = self.model.body("guard").id
        self.hand_root = self.model.body("allegro_attachment").id
        self.tool_bodies = descendants(self.model, self.hammer_body_id)
        self.hand_bodies = descendants(self.model, self.hand_root)
        self.guard_collision = False
        self.guard_first_collision = None
        self.held_this_step = False
        self.hammer_route_history = []

    def reset(self, **kwargs):
        self.guard_collision = False
        self.guard_first_collision = None
        self.held_this_step = False
        _, info = super().reset(**kwargs)
        table = self.model.geom("table_collision").id
        surface = self.data.geom_xpos[table, 2] + self.model.geom_size[table, 2]
        self.model.body_pos[self.guard_body, 2] = surface + 0.15
        # A common layout constraint keeps the complete tool behind the guard.
        # Retain the sampled x/yaw and move backward only when clearance is absent.
        _, high = visual_bounds(
            self.model, self.data.geom_xpos, self.data.geom_xmat, self.hammer_body_id
        )
        clearance_shift = max(0.0, float(high[1]) + 0.33)
        self.data.jnt("hammer_joint").qpos[1] -= clearance_shift
        mujoco.mj_forward(self.model, self.data)
        self.previous_face_z = float(self.data.geom_xpos[self.face_geom_id, 2])
        info["initial_state"]["orig_hammer_pose"] = self.data.jnt("hammer_joint").qpos.copy()
        camera = self.model.camera("front").id
        rotation = self.data.cam_xmat[camera].reshape(3, 3)
        origin = self.data.cam_xpos[camera]
        points = np.array([[-0.38, -0.285, surface + 0.2], [-0.12, -0.285, surface + 0.2]])
        local = (points - origin) @ rotation
        projected_x = local[:, 0] / -local[:, 2]
        self.passage_order = [-1, 1] if projected_x[0] < projected_x[1] else [1, -1]
        self.route = self.new_route()
        self.hammer_route_history = [self.route_fact(False)]
        self.route.update(self.hammer_route_history[0])
        info.update(clearance_shift_m=clearance_shift, passage_order=self.passage_order)
        return self.observation(), info

    def new_route(self):
        position = self.data.geom_xpos[self.guard_geom]
        size = self.model.geom_size[self.guard_geom]
        sign = self.passage_order[0 if self.condition == "A" else 1]
        return SidePassage(sign, position - size, position + size)

    def record_contacts(self):
        for contact in self.data.contact[: self.data.ncon]:
            a, b = map(int, contact.geom)
            ba, bb = int(self.model.geom_bodyid[a]), int(self.model.geom_bodyid[b])
            if (ba in self.hand_bodies and bb in self.tool_bodies) or (
                bb in self.hand_bodies and ba in self.tool_bodies
            ):
                self.held_this_step = True
            if self.guard_geom in (a, b):
                other = b if a == self.guard_geom else a
                body = int(self.model.geom_bodyid[other])
                if body in self.tool_bodies | self.hand_bodies:
                    if not self.guard_collision:
                        self.guard_first_collision = {
                            "time": float(self.data.time),
                            "body": self.model.body(body).name,
                            "geom": other,
                            "distance": float(contact.dist),
                        }
                    self.guard_collision = True

    def apply_arm_control(self):
        self.record_contacts()
        super().apply_arm_control()

    def route_fact(self, native_success):
        bounds = {}
        for key, body in (("tool_bounds", self.hammer_body_id), ("hand_bounds", self.hand_root)):
            bounds[key] = [
                value.tolist()
                for value in visual_bounds(
                    self.model, self.data.geom_xpos, self.data.geom_xmat, body
                )
            ]
        return {
            **bounds,
            "held": self.held_this_step,
            "collision": self.guard_collision,
            "native_success": bool(native_success),
            "nail_depth": float(self.state_machine.depth),
        }

    def score_fact(self, fact):
        route_ok = self.route.update(fact)
        return {
            "is_success": bool(route_ok and fact["native_success"]),
            "native_success": fact["native_success"],
            "nail_depth": fact["nail_depth"],
            "route_failed": self.route.failed,
            "crossed": self.route.crossed,
            "guard_collision": self.guard_collision,
            "first_contact": self.guard_first_collision,
            "route": fact,
        }

    def step(self, action):
        self.held_this_step = False
        obs, _, _, truncated, native = super().step(action)
        self.record_contacts()
        fact = self.route_fact(native["is_success"])
        self.hammer_route_history.append(fact)
        info = self.score_fact(fact)
        info.update(hammer_hit=native["hammer_hit"], impact_velocity=min(self.velocity_history))
        return obs, float(info["is_success"]), info["is_success"], truncated, info

    def rescore_history(self):
        self.route = self.new_route()
        info = {"is_success": False}
        for fact in self.hammer_route_history:
            info = self.score_fact(fact)
        return info
