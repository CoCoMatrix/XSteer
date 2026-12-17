"""Evaluation seed -> byte-pinned layout file for Spatial and Motion variants.

Each task keeps its layouts in env/layouts/<task>/ and lists them in
env/layouts/<task>.sources.json under "seeds": {seed: {"local_path", "sha256", ...}}.
A seed is a key of that map, not an index into the installed upstream files, so
shared RoboDojo assets are never read or renumbered. How each file was made
(official copy or seeded jitter) is recorded next to it in the same map.
"""

import json
from hashlib import sha256
from pathlib import Path

LAYOUT_ROOT = Path(__file__).resolve().parents[1] / "env/layouts"


def seed_layouts(task):
    """Return {seed: path} for every pinned layout of a task, checking each sha256."""
    sources = json.loads((LAYOUT_ROOT / f"{task}.sources.json").read_text())
    paths = {}
    for seed, record in sources["seeds"].items():
        path = LAYOUT_ROOT / record["local_path"]
        if sha256(path.read_bytes()).hexdigest() != record["sha256"]:
            raise ValueError(f"Pinned layout {path} differs from its recorded sha256")
        paths[int(seed)] = path
    return paths


def install_seed_layouts(manager, paths):
    """Point a native SeedManager at the pinned files; keys are the evaluation seeds."""
    manager.seed_info = {seed: {"scene_layout": str(path)} for seed, path in paths.items()}
    manager.seed_list = sorted(paths)
    manager.st_idx, manager.ed_idx, manager.idx = 0, len(paths), 0
    manager._current_batch_seeds = None


def require_seed(env, seed):
    manager = getattr(env, "seed_manager", None)
    if seed is None or len(seed) != 1 or int(seed[0]) not in getattr(manager, "seed_info", {}):
        raise ValueError(f"Seed {seed} has no pinned layout for {type(env).__name__}")
