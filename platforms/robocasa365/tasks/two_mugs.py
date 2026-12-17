from pathlib import Path

import numpy as np
from robocasa.environments.kitchen.atomic.kitchen_pick_place import PickPlaceCounterToCabinet
from robocasa.models import assets_root
from robocasa.utils import object_utils as OU

from .common import cabinet_success


class TwoMugsToCabinet(PickPlaceCounterToCabinet):
    """Mother task: PickPlaceCounterToCabinet.
    Change: two copies of one mug on the counter, with side selecting the target.
    Success: native PickPlaceCounterToCabinet success + exclusive side-named mug.
    """

    def __init__(self, side, **kwargs):
        if side not in ("left", "right"):
            raise ValueError("side must be left or right")
        self.side = side
        super().__init__(**kwargs)

    def _get_obj_cfgs(self):
        # mug_0 exists on disk but is excluded from the upstream object registry.
        mesh = Path(assets_root) / "objects/objaverse/mug/mug_1/model.xml"
        size = (0.14, 0.18)
        margin = 0.04
        regions = self.counter.get_reset_regions(self, ref=self.cab)
        region = next(iter(regions.values()), None)
        positions = (-0.65, 0.65)
        if region is not None:
            half_span = (region["size"][0] - margin - size[0]) / 2
            if half_span > 0:
                # Fit the pair as close to the cabinet as the usable surface allows.
                half_separation = min(0.13, half_span)
                cabinet_x = OU.get_rel_transform(self.counter, self.cab)[0][0]
                center = np.clip(
                    cabinet_x - region["offset"][0],
                    -half_span + half_separation,
                    half_span - half_separation,
                )
                positions = tuple((center + sign * half_separation) / half_span for sign in (-1, 1))
        return [
            dict(
                name=f"mug_{side}",
                obj_groups=str(mesh),
                reset_region=region,
                placement=dict(
                    fixture=self.counter,
                    sample_region_kwargs=dict(ref=self.cab),
                    size=size,
                    margin=margin,
                    pos=(x, -1.0),
                    offset=(0, 0.10),
                    rotation=0,
                ),
            )
            for side, x in zip(("left", "right"), positions, strict=True)
        ]

    def get_obj_lang(self, obj_name=None, get_preposition=False):
        return super().get_obj_lang(obj_name or f"mug_{self.side}", get_preposition)

    def get_ep_meta(self):
        return {**super().get_ep_meta(), "lang": f"Put the {self.side} mug in the cabinet."}

    def _check_success(self):
        target = f"mug_{self.side}"
        other = "mug_right" if self.side == "left" else "mug_left"
        return cabinet_success(self, target, self.cab) and not OU.obj_inside_of(
            self, other, self.cab
        )


def solve(adapter, entry):
    """Prove predicate satisfiability and distinguishability, not robot feasibility."""
    env = adapter.env
    mug = env.objects[f"mug_{entry.task_kwargs['side']}"]
    origin, px, py, _ = next(iter(env.cab.get_int_sites(relative=False).values()))
    center = (px + py) / 2
    center[2] = origin[2] - mug.bottom_offset[2] + 0.01
    env.sim.data.set_joint_qpos(mug.joints[0], np.r_[center, 1, 0, 0, 0])
    env.sim.forward()
    for _ in range(5):
        adapter.step(adapter.noop_action())
