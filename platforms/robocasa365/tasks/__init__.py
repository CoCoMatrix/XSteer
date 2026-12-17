"""Register the benchmark tasks with RoboCasa at import time."""

from . import composition_tasks, novel, placement_tasks, semantic_cabinet
from .two_mugs import solve

SOLVERS = {"TwoMugsToCabinet": solve}
SOLVERS.update(
    {
        f"PickPlaceCounterToCabinet_semantic_{category}": semantic_cabinet.solve
        for category in semantic_cabinet.CATEGORIES
    }
)


SOLVERS.update(placement_tasks.SOLVERS)
SOLVERS.update(composition_tasks.SOLVERS)
SOLVERS.update(novel.SOLVERS)
