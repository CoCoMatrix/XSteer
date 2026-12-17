"""GR1 task registration and predicate diagnostics."""

from .catalog import NOVEL_TASKS, PROPOSALS


def register_tasks():
    import robocasa

    if not hasattr(robocasa, "Tabletop"):
        raise RuntimeError("GR1 requires the isolated robocasa-gr1-tabletop-tasks environment")

    # Importing the classes registers them with robosuite's environment metaclass.
    from . import composition, motion, novel, rebind, semantic, spatial  # noqa: F401


def solve(adapter, entry):
    from .diagnostics import solve as diagnostic_solve

    return diagnostic_solve(adapter, entry)


SOLVERS = {NOVEL_TASKS.get(name, name): solve for name in PROPOSALS}
