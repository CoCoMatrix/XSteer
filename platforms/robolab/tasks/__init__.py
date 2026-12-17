"""RoboLab tasks: one generated environment per scene file, scored per condition."""

from ..scenes import SCENES
from .solvers import solve

SOLVERS = {scene.task: solve for scene in SCENES.values()}
