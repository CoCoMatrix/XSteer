"""Register every DexSuite benchmark scene as a DexSuite task at import time."""

from ..scenes import SCENES
from .scene_env import register
from .solvers import solve

for _scene in SCENES.values():
    register(_scene)

SOLVERS = {scene.task: solve for scene in SCENES.values()}
