"""cover_blocks with a rebound uncover order; cover phase and scene are unchanged."""

import numpy as np
from task.RoboDojo.tasks.cover_blocks import cover_blocks

from platforms.robodojo.tasks._rebind_catalog import COVER_COLORS as COLORS
from platforms.robodojo.tasks._rebind_catalog import COVER_TRAINED as TRAINED_ORDER
from platforms.robodojo.tasks._rebind_catalog import cover_instruction as instruction
from platforms.robodojo.tasks._rebind_order import validate_permutation
from platforms.robodojo.tasks._rebind_scene import RebindMixin, set_pose, settle

CUPS = ("cup0", "cup1", "cup2")
MOVE_LIMIT = 0.05  # native query: is_moved(dis_threshold=0.05) must never fire


class cover_blocks_rebind(RebindMixin, cover_blocks):
    mother_task = "cover_blocks"
    # Pinned byte copies of the official eval layouts; sources: cover_blocks_rebind.seeds50.json.
    layout_dir = "cover_blocks_rebind"

    def __init__(self, config, app, *, uncover_order=TRAINED_ORDER, **kwargs):
        self.uncover_order = validate_permutation(uncover_order, COLORS)
        self._sampling = False
        super().__init__(config, app, **kwargs)
        self._rebind_init()

    def run_reward(self):
        self._load_records()
        rm = self.reward_manager
        self._cups_down = [rm.is_axis_up(label=c, axis=[0, 0, -1], threshold=10) for c in CUPS]
        self._covered = {
            c: rm.is_A_covered_by_any_of_B(label_A=c, label_B_list=list(CUPS)) for c in COLORS
        }
        self._initial = {c: self._pose(c)[0] for c in COLORS}
        # Native left/middle/right is by block x at reset; colors are shuffled per seed.
        self.spatial_order = tuple(sorted(COLORS, key=lambda c: self._initial[c][0]))
        self._start_history()

    def _milestones(self):
        active = set()
        for c in COLORS:
            if np.linalg.norm(self._pose(c)[0][:2] - self._initial[c][:2]) > MOVE_LIMIT:
                active.add(f"moved:{c}")
        if not self._all(self._cups_down):
            return active
        covered = {c for c in COLORS if self._ok(self._covered[c])}
        active |= {f"covered:{c}" for c in covered}
        if covered == set(COLORS):
            active.add("all_covered")
        if "all_covered" in self.history.first or "all_covered" in active:
            active |= {f"uncovered:{c}" for c in set(COLORS) - covered}
        return active

    def _judge(self):
        cover = self.history.first_order([f"covered:{c}" for c in self.spatial_order])
        uncover = self.history.first_order([f"uncovered:{c}" for c in self.uncover_order])
        all_covered_first = self.history.first.get("all_covered")
        uncover_after_cover = all_covered_first is not None and all(
            self.history.first.get(f"uncovered:{c}", 0) > all_covered_first for c in COLORS
        )
        current = self._milestones()
        rubric = {
            "cover_order_valid": cover["order_valid"],
            "uncover_order_valid": uncover["order_valid"],
            "uncover_after_cover": uncover_after_cover,
            "all_uncovered_now": all(f"covered:{c}" not in current for c in COLORS)
            and self._all(self._cups_down),
            "blocks_not_moved": not any(k.startswith("moved:") for k in self.history.first),
            **self._home_and_open(),
            "violations": cover["violations"] + uncover["violations"],
        }
        rubric.pop("grippers_open")  # the mother does not require open grippers
        rubric["success"] = all(v for k, v in rubric.items() if k != "violations")
        return {"success": rubric["success"], "rubric": rubric}

    def gen_instruction(self, env_idx):
        return [instruction(self.uncover_order)]


def solve(adapter, entry):
    """State fixture: drop each upside-down cup over a block, then lift them off."""
    env = adapter.env
    home = {c: env._pose(c) for c in CUPS}
    # cups sorted by x so cup i covers the i-th block from the left
    cups = sorted(CUPS, key=lambda c: home[c][0][0])
    assignment = dict(zip(env.spatial_order, cups, strict=True))
    for color in env.spatial_order:
        cup = assignment[color]
        p, q = home[cup]
        block = env._pose(color)[0]
        set_pose(env, cup, [block[0], block[1], p[2] + 0.002], q)
        settle(adapter, 0.6)
    for color in env.uncover_order:
        cup = assignment[color]
        set_pose(env, cup, *home[cup])
        settle(adapter, 0.6)
    settle(adapter, 0.5)
    result = adapter.check_success(entry)
    if not result["success"]:
        raise RuntimeError(f"cover_blocks_rebind fixture failed: {result}")
