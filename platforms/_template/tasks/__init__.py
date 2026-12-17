"""Import task modules to register them before creating a simulator environment."""

from . import two_mugs

SOLVERS = {"TwoMugs": two_mugs.solve}
