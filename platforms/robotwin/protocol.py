"""Formal evaluation protocol for RoboTwin 2.0 (applied when a suite version is frozen).

- Evaluated entries: every entry outside a counterfactual group and the first member of each
  group (its OOD condition "A").
- 25 episodes per entry on expert-checked seeds (eval_seeds.json, "rule"): from seed 100000
  in order, a seed was kept when the registered reference solver succeeded for every member of
  the entry's counterfactual group. eval_seeds.json lists the first 100 kept (the official
  RoboTwin count); the suite evaluates the first 25 of them.
- The same seed can build a different scene on another machine, so the adapter checks every
  eval seed again where the evaluation runs, as RoboTwin's own evaluation does: when the
  reference solver fails on the scene, the next scene seed derived from the eval seed is used.
- Steps per episode: the platform's own episode limit.
"""

import hashlib
import json
from pathlib import Path

from xsteer.suite_builder import primary_entry_ids

TRIALS = 25
DATA = json.loads((Path(__file__).resolve().parent / "eval_seeds.json").read_text())


def fingerprint(entry):
    """What the kept seeds depend on; they must be regenerated when it changes."""
    fields = {"task": entry.task, "base_task": entry.base_task, "task_kwargs": entry.task_kwargs}
    return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()[:16]


def eval_spec(entry, entries):
    if entry.entry_id not in primary_entry_ids(entries):
        return None
    record = DATA["entries"].get(entry.entry_id)
    if record is None:
        raise ValueError(f"{entry.entry_id} has no expert-checked seeds in eval_seeds.json")
    if record["fingerprint"] != fingerprint(entry):
        raise ValueError(
            f"{entry.entry_id} changed since its seeds in eval_seeds.json were checked; "
            "check them again before freezing a suite"
        )
    return {"eval_seeds": list(record["eval_seeds"][:TRIALS])}
