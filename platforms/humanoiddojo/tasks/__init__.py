"""check_task solvers for every HumanoidDojo entry task (see solvers.py)."""

from ..scenes import OFFICIAL, SCENES
from .solvers import solve

SOLVERS = {scene.task: solve for scene in SCENES.values()}
SOLVERS.update({f"hd_{task.lower()}": solve for task in OFFICIAL})
