"""Register every ManiSkill3 benchmark scene as a ManiSkill3 environment at import time."""

from ..scenes import SCENES
from .scene_env import register

for _scene in SCENES.values():
    register(_scene)

from .solvers import solve  # noqa: E402

SOLVERS = {scene.task: solve for scene in SCENES.values()}
