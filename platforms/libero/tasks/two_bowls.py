"""Two conditions of one tabletop scene with identical bowls."""

import numpy as np
from libero.libero.envs.bddl_base_domain import register_problem
from libero.libero.envs.problems.libero_tabletop_manipulation import Libero_Tabletop_Manipulation
from libero.libero.envs.regions import REGION_SAMPLERS

BOWLS = ("akita_black_bowl_1", "akita_black_bowl_2")


@register_problem
class XSteerTwoBowls(Libero_Tabletop_Manipulation):
    """Mother: pick up the black bowl from table center and place it on the plate.
    Change: choose between identical bowls by their initial agentview image position.
    Success: native LIBERO On success + initial side binding and other-bowl exclusion.
    """

    side = "left"

    def bind_side(self, side):
        if side not in ("left", "right"):
            raise ValueError(side)
        self.side = side
        from platforms.libero.sim import camera
        from xsteer.primitives.projection import project_points

        K, pose = camera(self.sim.model._model, self.sim.data._data, "agentview", 256, 256)
        positions = np.array([self.sim.data.body_xpos[self.obj_body_id[b]] for b in BOWLS])
        pixels, depth = project_points(positions, K, pose)
        if np.any(depth <= 0):
            raise ValueError("TwoBowls initial objects must be in front of agentview")
        ordered = [BOWLS[i] for i in np.argsort(pixels[:, 0])]
        self.chosen, self.other = ordered if side == "left" else ordered[::-1]

    def _check_success(self):
        if not hasattr(self, "chosen"):
            return False
        return bool(
            self._eval_predicate(["on", self.chosen, "plate_1"])
            and not self._eval_predicate(["on", self.other, "plate_1"])
        )


REGION_SAMPLERS["xsteertwobowls"] = dict(REGION_SAMPLERS["libero_tabletop_manipulation"])


def solve(adapter, entry):
    """Place the chosen bowl on the support and settle with physics for satisfiability."""
    env = adapter.env.env
    bowl = env.get_object(env.chosen)
    plate = env.get_object("plate_1")
    pos = env.sim.data.body_xpos[env.obj_body_id["plate_1"]].copy()
    pos[2] += plate.top_offset[2] - bowl.bottom_offset[2] + 0.002
    env.sim.data.set_joint_qpos(bowl.joints[0], np.r_[pos, 1.0, 0.0, 0.0, 0.0])
    env.sim.forward()
    for _ in range(8):
        adapter.step(adapter.noop_action())
