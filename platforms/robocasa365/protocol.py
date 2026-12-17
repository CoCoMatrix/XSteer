"""Formal evaluation protocol for RoboCasa365 (applied when a suite version is frozen).

- Evaluated entries: every entry outside a counterfactual group and the first member of each
  group (its OOD condition "A").
- 25 episodes per entry on seeds 0..24.
- Steps per episode: 900, Composition 1500, Novel 2250.
- Scenes are generated from the seed, so every machine needs the same asset set; in particular
  the full aigen object set (see docs/evaluation.md).
"""

from xsteer.schema.suite import Split
from xsteer.suite_builder import primary_entry_ids

TRIALS = 25
MAX_STEPS = {Split.COMPOSITION: 1500, Split.NOVEL: 2250}
DEFAULT_MAX_STEPS = 900


def eval_spec(entry, entries):
    if entry.entry_id not in primary_entry_ids(entries):
        return None
    return {
        "eval_seeds": list(range(TRIALS)),
        "max_steps": MAX_STEPS.get(entry.split, DEFAULT_MAX_STEPS),
    }


def standard_spec(task):
    """The mother task itself (xsteer/standard.py): seeds 0..24, 900 steps."""
    return {"eval_seeds": list(range(TRIALS)), "max_steps": DEFAULT_MAX_STEPS}
