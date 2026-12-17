"""Full-geometry front/rear placement using the native folding task."""

import numpy as np
from dexjoco.envs.fold_glasses import FoldGlassesEnv

from platforms.dexjoco.geometry import descendants, visual_bounds


class GlassesRegionEnv(FoldGlassesEnv):
    """Mother task: fold_glasses.
    Change: choose front/rear case region fixed from the initial camera.
    Success: native folding, entire glasses inside, released and stable for 50 steps.
    """

    def __init__(self, *, condition, **kwargs):
        if condition not in ("A", "B"):
            raise ValueError("Expected region condition A or B")
        self.condition = condition
        super().__init__(**kwargs)
        self.target_bodies = descendants(self.model, self.glass_body_id)
        self.hand_bodies = descendants(self.model, self.model.body("allegro_palm").id)
        self.region_history = []
        self.region_steps = 0

    def reset(self, **kwargs):
        observation, info = super().reset(**kwargs)
        rotation = self.data.xmat[self.box_body_id].reshape(3, 3)
        camera_delta = (
            self.data.cam_xpos[self.front_camera_id] - self.data.xpos[self.box_body_id]
        ) @ rotation
        self.region_axis = int(np.argmax(np.abs(camera_delta[:2])))
        self.region_sign = float(np.sign(camera_delta[self.region_axis]))
        self.region_history = []
        self.region_steps = 0
        return observation, info

    def placement_facts(self, native_success):
        rotation = self.data.xmat[self.box_body_id].reshape(3, 3)
        position = self.data.xpos[self.box_body_id]
        positions = (self.data.geom_xpos - position) @ rotation
        matrices = np.einsum("ij,njk->nik", rotation.T, self.data.geom_xmat.reshape(-1, 3, 3))
        low, high = visual_bounds(self.model, positions, matrices, self.glass_body_id)
        released = True
        for contact in self.data.contact[: self.data.ncon]:
            a, b = (int(self.model.geom_bodyid[g]) for g in contact.geom)
            if (a in self.hand_bodies and b in self.target_bodies) or (
                b in self.hand_bodies and a in self.target_bodies
            ):
                released = False
                break
        # Box walls give +/- .145 m interior; floor top is -.045, rim is .0475.
        # A 1 mm tolerance accommodates measured contact penetration at rest.
        inside = bool(
            np.all(low >= [-0.146, -0.146, -0.046]) and np.all(high <= [0.146, 0.146, 0.0485])
        )
        speed = float(np.linalg.norm(self.data.cvel[self.glass_body_id]))
        return {
            "native_success": bool(native_success),
            "fold_angles": [
                float(self.data.sensor(f"glass_joint_{i}_pos").data[0]) for i in [0, 1]
            ],
            "inside": inside,
            "released": released,
            "stable": speed < 0.02,
            "centre": ((low + high) / 2).tolist(),
            "bounds": [low.tolist(), high.tolist()],
        }

    def _advance_region(self, fact):
        signed = fact["centre"][self.region_axis] * self.region_sign
        selected = signed >= 0.025 if self.condition == "A" else signed <= -0.025
        active = selected and all(
            fact[k] for k in ["native_success", "inside", "released", "stable"]
        )
        self.region_steps = self.region_steps + 1 if active else 0
        return self.region_steps >= 50

    def step(self, action):
        obs, _, terminated, truncated, info = super().step(action)
        fact = self.placement_facts(info["is_success"])
        self.region_history.append(fact)
        success = self._advance_region(fact)
        return (
            obs,
            float(success),
            success,
            truncated,
            dict(
                info,
                native_success=info["is_success"],
                is_success=success,
                region_steps=self.region_steps,
                placement=fact,
            ),
        )

    def rescore_history(self):
        self.region_steps = 0
        success = False
        for fact in self.region_history:
            success = self._advance_region(fact)
        return {
            "is_success": success,
            "region_steps": self.region_steps,
            "placement": self.region_history[-1] if self.region_history else None,
        }
