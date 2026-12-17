"""Formal evaluation protocol for RoboCasa GR1 Tabletop (applied when a suite version is frozen).

- Evaluated entries: every entry outside a counterfactual group and the first member of each
  group (its OOD condition "A").
- 10 episodes per entry on seeds 100000..100009 (the official RoboCasa GR1 rollout protocol
  runs 10 episodes per task).
- Steps per episode: 720 (official), Composition 1440.
"""

from xsteer.schema.suite import Split
from xsteer.suite_builder import primary_entry_ids

TRIALS = 10
FIRST_SEED = 100000
MAX_STEPS = 720
COMPOSITION_MAX_STEPS = 1440


def eval_spec(entry, entries):
    if entry.entry_id not in primary_entry_ids(entries):
        return None
    steps = COMPOSITION_MAX_STEPS if entry.split is Split.COMPOSITION else MAX_STEPS
    return {"eval_seeds": list(range(FIRST_SEED, FIRST_SEED + TRIALS)), "max_steps": steps}


def standard_spec(task):
    """The mother task itself (xsteer/standard.py), on the same seeds and step limit. The
    Semantic / Spatial mother tasks (Pretrain*) are not in the 24-task GR1 training data, so
    for those variants the reference is an unseen task in the same scene."""
    return {"eval_seeds": list(range(FIRST_SEED, FIRST_SEED + TRIALS)), "max_steps": MAX_STEPS}
