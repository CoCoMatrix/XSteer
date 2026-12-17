"""Locate the installed HumanoidDojo runtime and put its modules on sys.path.

Nothing here imports MuJoCo. ``HUMANOIDDOJO_HOME`` points at the install root made by
env/install.sh (default: the shared CPFS install). The layout under it:

  HumanoidDojo-Benchmark/                upstream checkout (pinned commit, see env/README.md)
  eval_home/xr1-runtime/runtime/xr1-741  reference physics/controller/renderer runtime
  eval_home/full40/bundle                full40 scene delivery (task numbering, scene archive)
  evalws/                                prepared task models (evaluate.py prepare)
  envs/eval-sim, envs/eval-isaac         Python 3.11 environments
"""

from __future__ import annotations

import json
import os
import sys
from functools import cache
from pathlib import Path

# Where env/install.sh put the HumanoidDojo checkout, runtime and assets.
HOME = Path(
    os.environ.get("HUMANOIDDOJO_HOME", str(Path.home() / ".cache" / "xsteer" / "humanoiddojo"))
)
REFERENCE = HOME / "eval_home/xr1-runtime/runtime/xr1-741"
SERVICE = REFERENCE / "active/releases/outcome_compact_v2_20261202"
BUNDLE = HOME / "eval_home/full40/bundle"
WORKSPACE = Path(os.environ.get("HUMANOIDDOJO_WORKSPACE", HOME / "evalws"))
ISAAC_PYTHON = Path(
    os.environ.get("HUMANOIDDOJO_ISAAC_PYTHON", HOME / "envs/eval-isaac/bin/python")
)
UPSTREAM = HOME / "HumanoidDojo-Benchmark"
DATASET = HOME / "data/dataset/Humanoid-Main%20"
SCENE_DIRS = {"H": "Apartment", "O": "Office", "R": "Retail", "I": "Industry"}


def read(path):
    return json.loads(Path(path).read_text())


@cache
def capture_config() -> dict:
    """The reference capture configuration (deployment/config.json)."""
    return read(REFERENCE / "deployment/config.json")


@cache
def public_to_internal() -> dict[str, str]:
    return read(BUNDLE / "task-numbering.json")["public_to_runtime"]


@cache
def assets() -> dict:
    """Prepared task assets (model paths are absolute inside WORKSPACE)."""
    return read(WORKSPACE / "assets-manifest.json")["tasks"]


@cache
def main_paths() -> list[str]:
    c = capture_config()
    return [
        str(SERVICE),
        c["batch_dir"],
        c["scoring_dir"],
        c["humanoidbench_dir"],
        c["controller_dir"],
    ]


def setup_paths() -> None:
    """Same module search order as simulation_worker.py + native_worker.paths()."""
    for p in reversed(main_paths()):
        if p not in sys.path:
            sys.path.insert(0, p)


# The Main runtime and the five-finger bundle ship different modules under the same names
# (sonic_policy_backend, g1_humanoidbench_bridge, ...). One process can host both: switching
# family stashes the other family's modules and puts its own paths first.
_ACTIVE = {"family": None}
_STASH: dict[str, dict] = {}


def activate(family: str, paths: list[str]) -> None:
    import os

    if _ACTIVE["family"] == family:
        return
    names = set()
    for fam_paths in (paths, *[v["paths"] for v in _STASH.values()]):
        for d in fam_paths:
            if os.path.isdir(d):
                for n in os.listdir(d):
                    if n.endswith(".py") or os.path.isdir(os.path.join(d, n)):
                        names.add(n.removesuffix(".py"))
    previous = _ACTIVE["family"]
    if previous is not None:
        mods = {k: sys.modules.pop(k) for k in list(sys.modules) if k.split(".")[0] in names}
        _STASH[previous] = {"modules": mods, "paths": _STASH.get(previous, {}).get("paths", [])}
        for d in _STASH[previous]["paths"]:
            while d in sys.path:
                sys.path.remove(d)
    entry = _STASH.get(family, {"modules": {}, "paths": paths})
    sys.modules.update(entry["modules"])
    for d in reversed(paths):
        while d in sys.path:
            sys.path.remove(d)
        sys.path.insert(0, d)
    _STASH[family] = {"modules": {}, "paths": paths}
    _ACTIVE["family"] = family


def dataset_dir(public_task: str, hz: int = 50) -> Path:
    return DATASET / SCENE_DIRS[public_task[0]] / public_task / f"{hz}hz"
