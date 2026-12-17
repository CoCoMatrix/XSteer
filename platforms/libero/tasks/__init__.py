"""LIBERO example solvers (simulator imported on demand)."""

from functools import partial

from .instruct_catalog import CANDIDATES
from .instruct_env import definition


def solve(adapter, entry):
    from .two_bowls import solve as solve_bowls

    return solve_bowls(adapter, entry)


SOLVERS = {"XSteerTwoBowls": solve}


def two_bowls_definition():
    from pathlib import Path

    from . import two_bowls

    return Path(two_bowls.__file__).with_name("two_bowls.bddl")


def configure_two_bowls(env, kwargs):
    env.bind_side(kwargs["side"])


TASK_BDDL = {"XSteerTwoBowls": two_bowls_definition}
TASK_CONFIGURE = {"XSteerTwoBowls": configure_two_bowls}


def solve_candidate(adapter, entry):
    from .instruct_solver import solve

    solve(adapter.env.env, entry.task_kwargs["condition"])


TASK_BDDL.update({name: partial(definition, name) for name in CANDIDATES})
SOLVERS.update(dict.fromkeys(CANDIDATES, solve_candidate))
