"""Byte-pinned official layouts for task-local pilots; shared assets stay untouched.

Seed 0 maps explicitly to the selected official file index; further seeds are
listed in the task's sources.json. Neither depends on SeedManager's ordinal
enumeration of installed files.
"""

from copy import deepcopy
from hashlib import sha256
from pathlib import Path

from ._motion_scene import MotionSceneMixin

LAYOUTS = {
    "deposit_coin": {
        0: "53bd0820af9e5a8156e3ad0689f6ebbf40c28189c04991fb31d1d57ab3037f5f",
        2: "cead76f03f6c425eae5bb486a210a346d1d1e6f681774d78b363098393485b2e",
    },
    "insert_key": {
        0: "2e8349f7073e2f0c20c3bc2fff8bd3c3e0de0719e4460e62cf39d2d6f69544c9",
        1: "0636e9554cbce367e3a4c6db075c9314db6b85b01d57900a05b55b963643f207",
    },
    "plug_in_charger": {
        0: "0fb33f8293090054014dc47c943d6388aa529acd2f2d4a5e2499834515012003",
        1: "d1a08fed73617bad21504e4ec1a897ccb8684b96b1cdfd9d8c1203a445b5c41d",
    },
}


def pinned_layout_path(mother, index):
    if isinstance(index, bool) or not isinstance(index, int) or index not in LAYOUTS[mother]:
        raise ValueError(f"Unsupported official {mother} layout index: {index!r}")
    path = (
        Path(__file__).resolve().parents[1] / "env/layouts" / f"{mother}_motion" / f"{index}.json"
    )
    if sha256(path.read_bytes()).hexdigest() != LAYOUTS[mother][index]:
        raise ValueError(f"Pinned official {mother}_{index}.json differs from upstream bytes")
    return path


def configure_pinned_layout(env, mother, index):
    """Seed 0 stays the approved official file `index`; other seeds come from sources.json."""
    from env.seed_manager.seed_manager import SeedManager

    from ._seed_layouts import install_seed_layouts, seed_layouts

    if env.eval_seed != 0 or env.num_envs != 1:
        raise ValueError("Pinned Motion pilots use layout set 0 and one environment")
    config = deepcopy(env.eval_cfg)
    config["task_name"] = mother
    manager = SeedManager(config)
    manager.init_eval()
    paths = seed_layouts(f"{mother}_motion")
    if paths[0] != pinned_layout_path(mother, index):
        raise ValueError(f"Seed 0 of {mother}_motion must be official layout {index}")
    install_seed_layouts(manager, paths)
    env.seed_manager = manager
    env.motion_layout_provenance = {
        "pilot_seed": 0,
        "layout_set": 0,
        "official_layout_index": index,
        "upstream_file": f"Assets/Eval_Layout/RoboDojo/arx_x5/0/{mother}_{index}.json",
        "sha256": LAYOUTS[mother][index],
        "seed_layouts": "env/layouts/" + mother + "_motion.sources.json",
    }


class PinnedObstacleMotionMixin(MotionSceneMixin):
    """Revised obstacle tasks only; existing accepted Motion tasks are unchanged."""

    def configure_evaluation(self):
        configure_pinned_layout(self, self.mother_task, self.official_layout_index)
