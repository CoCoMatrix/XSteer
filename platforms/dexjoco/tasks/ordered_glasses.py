"""Native glasses with strict, initial-view left/right folding order."""

import numpy as np
from dexjoco.envs.fold_glasses import FoldGlassesEnv

from platforms.dexjoco.geometry import visual_center
from platforms.dexjoco.tasks.fold_order import FoldOrder
from platforms.dexjoco.tasks.glasses_region import GlassesRegionEnv


class OrderedGlassesEnv(GlassesRegionEnv):
    """Mother task: fold_glasses.
    Change: finish the initial-view left/right temple before starting the other.
    Success: strict order, native folding, full case containment and stable release.
    """

    def reset(self, **kwargs):
        mode = self.render_mode
        self.render_mode = "none"
        try:
            obs, info = super().reset(**kwargs)
            hold = obs["agent_pos"].copy()
            # Native reset puts both hinge angles below their lower limits.
            # Settle by physical stepping with the robot held in its initial pose.
            for _ in range(100):
                obs, _, _, _, _ = FoldGlassesEnv.step(self, hold)
        finally:
            self.render_mode = mode
        self.fold_initial_angles = self.angles()
        if np.any(self.fold_initial_angles >= 1.1):
            raise ValueError("Ordered folding requires initially unfolded temples")
        points = np.array(
            [
                visual_center(
                    self.model,
                    self.data.geom_xpos,
                    self.data.geom_xmat,
                    int(self.model.jnt_bodyid[joint]),
                )
                for joint in self.glass_joint_ids
            ]
        )
        rotation = self.data.cam_xmat[self.front_camera_id].reshape(3, 3)
        camera_points = (points - self.data.cam_xpos[self.front_camera_id]) @ rotation
        if np.any(camera_points[:, 2] >= 0):
            raise ValueError("Temple mapping requires both temples in front of camera")
        self.fold_left_right = np.argsort(camera_points[:, 0] / -camera_points[:, 2]).tolist()
        self.fold_history = []
        self.fold_placement_steps = 0
        self.fold_sequence = self.new_sequence()
        info.update(
            is_success=False,
            settled_angles=self.fold_initial_angles.tolist(),
            left_right_joint_indices=self.fold_left_right,
            initialization_steps=100,
        )
        return self.observation(), info

    def angles(self):
        return np.array([float(self.data.sensor(f"glass_joint_{i}_pos").data[0]) for i in (0, 1)])

    def new_sequence(self):
        first = self.fold_left_right[0 if self.condition == "A" else 1]
        return FoldOrder(first=first, initial_angles=tuple(self.fold_initial_angles))

    def advance(self, fact):
        valid = self.fold_sequence.update(fact["fold_angles"])
        placed = valid and all(fact[k] for k in ("native_success", "inside", "released", "stable"))
        self.fold_placement_steps = self.fold_placement_steps + 1 if placed else 0
        return {
            "is_success": self.fold_placement_steps >= 50,
            "order_failed": self.fold_sequence.failed,
            "first_completed": self.fold_sequence.first_completed,
            "placement_steps": self.fold_placement_steps,
            "placement": fact,
        }

    def step(self, action):
        obs, _, _, truncated, info = FoldGlassesEnv.step(self, action)
        fact = self.placement_facts(info["is_success"])
        self.fold_history.append(fact)
        result = self.advance(fact)
        success = result["is_success"]
        return obs, float(success), success or result["order_failed"], truncated, result

    def rescore_history(self):
        self.fold_sequence = self.new_sequence()
        self.fold_placement_steps = 0
        result = {"is_success": False, "order_failed": False, "first_completed": False}
        for fact in self.fold_history:
            result = self.advance(fact)
        return result
